"""Shared-memory 2D run-length interval min/max kernel for non-separable 2D
footprints.

Encodes any 2D boolean footprint on the host into horizontal runs
``(ry, a, b)`` passed directly in CUDA kernel parameter memory (zero GPU
allocation, zero H2D copy). Each thread block loads a warp-coalesced
shared-memory tile with exact boundary handling, then computes ``ITEMS_X = 7``
adjacent horizontal output pixels per thread (odd stride avoids shared-memory
bank conflicts for 4-byte types) using shared interior reductions across every
horizontal run. For boolean inputs, runs are ordered longest-first with
per-thread early exit once all 7 output lanes saturate.
"""

from __future__ import annotations

import cupy
import numpy
from cupy._core._scalar import get_typename as _get_typename

from ._minmax_1d import _normalize_mode, _op_code

_SUPPORTED_MODES = frozenset(
    {
        "reflect",
        "grid-mirror",
        "nearest",
        "mirror",
        "constant",
        "grid-constant",
    }
)

_MAX_IV = 128
_MAX_SMEM_BYTES = 48 * 1024

_IV_STRUCT_DTYPE = numpy.dtype(
    [("n", numpy.int32), ("iv", numpy.uint32, (_MAX_IV,))]
)

_SUPPORTED_DTYPES = frozenset(
    {
        numpy.dtype(numpy.bool_),
        numpy.dtype(numpy.uint8),
        numpy.dtype(numpy.int8),
        numpy.dtype(numpy.uint16),
        numpy.dtype(numpy.int16),
        numpy.dtype(numpy.int32),
        numpy.dtype(numpy.uint32),
        numpy.dtype(numpy.int64),
        numpy.dtype(numpy.uint64),
        numpy.dtype(numpy.float32),
        numpy.dtype(numpy.float64),
    }
)


def _encode_intervals(host_fp, sort_longest_first=False):
    """Extract horizontal True runs ``(ry, a, b)`` from a 2D bool array.

    Each entry is packed into a ``uint32`` as ``(ry << 20) | (a << 10) | b``.
    Returns ``None`` if the footprint exceeds ``_MAX_IV`` runs or coordinate
    limits, or if the footprint is empty.
    """
    kh, kw = host_fp.shape
    if kh > 255 or kw > 511:
        return None
    padded = numpy.zeros((kh, kw + 2), dtype=numpy.int8)
    padded[:, 1:-1] = host_fp
    diff = padded[:, 1:] - padded[:, :-1]
    sy, sx = numpy.nonzero(diff == 1)
    if sy.size == 0 or sy.size > _MAX_IV:
        return None
    _, ex = numpy.nonzero(diff == -1)
    ex = ex - 1
    packed = (
        (sy.astype(numpy.uint32) << 20)
        | (sx.astype(numpy.uint32) << 10)
        | ex.astype(numpy.uint32)
    )
    if sort_longest_first and packed.size > 1:
        order = numpy.argsort(-(ex - sx), kind="stable")
        packed = packed[order]
    return packed


def _coord_map_code(mode):
    if mode == "constant":
        return ""
    if mode == "nearest":
        return """
__device__ __forceinline__ int map_coord(int i, int n) {
    if (i < 0) return 0;
    if (i >= n) return n - 1;
    return i;
}
"""
    if mode == "reflect":
        return """
__device__ __forceinline__ int map_coord(int i, int n) {
    if (i < 0 || i >= n) {
        if (i < 0) i = -1 - i;
        int n2 = n * 2;
        i %= n2;
        int m = n2 - 1 - i;
        i = (i < m) ? i : m;
    }
    return i;
}
"""
    if mode == "mirror":
        return """
__device__ __forceinline__ int map_coord(int i, int n) {
    if (i < 0 || i >= n) {
        if (n <= 1) return 0;
        int p = 2 * (n - 1);
        if (i < 0) i = -i;
        i %= p;
        int m = p - i;
        i = (i < m) ? i : m;
    }
    return i;
}
"""
    raise ValueError(f"Unsupported mode: {mode}")


@cupy._util.memoize(for_each_device=True)
def _get_rle_2d_kernel(ctype, is_bool, mode, func, tile_y):
    if is_bool:
        op_expr = "(a & b)" if func == "min" else "(a | b)"
        if func == "min":
            early_exit = (
                "if (!(acc[0] | acc[1] | acc[2] | acc[3] | "
                "acc[4] | acc[5] | acc[6])) break;"
            )
        else:
            early_exit = (
                "if (acc[0] & acc[1] & acc[2] & acc[3] & "
                "acc[4] & acc[5] & acc[6]) break;"
            )
    else:
        op_expr = _op_code(ctype, func)
        early_exit = ""

    coord_fn = _coord_map_code(mode)
    if mode == "constant":
        load_tile_body = """
    for (int sy = ly; sy < smem_h; sy += LOAD_ROWS) {
        const int gy = by - off_y + sy;
        T* srow = smem + sy * smem_w;
        if (gy >= 0 && gy < H) {
            const T* row_in = src + (long long)gy * W;
            for (int sx = lx; sx < smem_w; sx += 32) {
                const int gx = bx - off_x + sx;
                srow[sx] = (gx >= 0 && gx < W) ? row_in[gx] : cval;
            }
        } else {
            for (int sx = lx; sx < smem_w; sx += 32) {
                srow[sx] = cval;
            }
        }
    }
"""
    else:
        load_tile_body = """
    for (int sy = ly; sy < smem_h; sy += LOAD_ROWS) {
        const int gy = by - off_y + sy;
        const int my = (gy >= 0 && gy < H) ? gy : map_coord(gy, H);
        const T* row_in = src + (long long)my * W;
        T* srow = smem + sy * smem_w;
        for (int sx = lx; sx < smem_w; sx += 32) {
            const int gx = bx - off_x + sx;
            const int mx = (gx >= 0 && gx < W) ? gx : map_coord(gx, W);
            srow[sx] = row_in[mx];
        }
    }
"""

    code = f"""
typedef {ctype} T;
#define BLOCK_X 16
#define ITEMS_X 7
#define TILE_X (BLOCK_X * ITEMS_X)
#define TILE_Y {tile_y}
#define LOAD_ROWS ((BLOCK_X * TILE_Y) / 32)
#define MAX_IV {_MAX_IV}

struct IvBuf {{
    int n;
    unsigned int iv[MAX_IV];
}};

__device__ __forceinline__ T OP(T a, T b) {{
    return {op_expr};
}}

{coord_fn}

extern "C" __global__ void rle_2d_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int H,
    int W,
    int off_y,
    int off_x,
    int smem_h,
    int smem_w,
    T cval,
    IvBuf buf
) {{
    extern __shared__ unsigned char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BLOCK_X + tx;
    const int lx = tid & 31;
    const int ly = tid >> 5;
    const int bx = blockIdx.x * TILE_X;
    const int by = blockIdx.y * TILE_Y;

    // 32-wide warp-coalesced shared-memory tile load
    {load_tile_body}
    __syncthreads();

    const int oy = by + ty;
    const int ox = bx + tx * ITEMS_X;
    if (oy >= H || ox >= W) return;

    const int x0 = tx * ITEMS_X;
    const unsigned int first_iv = buf.iv[0];
    const int ry0 = (int)(first_iv >> 20);
    const int a0 = (int)((first_iv >> 10) & 0x3FFu);
    const T* srow0 = smem + (ty + ry0) * smem_w + x0;

    T acc[7];
    #pragma unroll
    for (int p = 0; p < 7; ++p) {{
        acc[p] = srow0[a0 + p];
    }}

    const int n_iv = buf.n;
    for (int i = 0; i < n_iv; ++i) {{
        const unsigned int packed = buf.iv[i];
        const int ry = (int)(packed >> 20);
        const int a = (int)((packed >> 10) & 0x3FFu);
        const int b = (int)(packed & 0x3FFu);
        const T* srow = smem + (ty + ry) * smem_w + x0;
        const int len = b - a + 1;

        if (len >= 7) {{
            T mid = srow[a + 6];
            for (int d = a + 7; d <= b; ++d) {{
                mid = OP(mid, srow[d]);
            }}
            T L5 = OP(srow[a + 5], mid);
            T L4 = OP(srow[a + 4], L5);
            T L3 = OP(srow[a + 3], L4);
            T L2 = OP(srow[a + 2], L3);
            T L1 = OP(srow[a + 1], L2);
            T L0 = OP(srow[a + 0], L1);
            T R0 = OP(mid, srow[b + 1]);
            T R1 = OP(R0, srow[b + 2]);
            T R2 = OP(R1, srow[b + 3]);
            T R3 = OP(R2, srow[b + 4]);
            T R4 = OP(R3, srow[b + 5]);
            T R5 = OP(R4, srow[b + 6]);
            acc[0] = OP(acc[0], L0);
            acc[1] = OP(acc[1], OP(L1, R0));
            acc[2] = OP(acc[2], OP(L2, R1));
            acc[3] = OP(acc[3], OP(L3, R2));
            acc[4] = OP(acc[4], OP(L4, R3));
            acc[5] = OP(acc[5], OP(L5, R4));
            acc[6] = OP(acc[6], R5);
        }} else if (len >= 4) {{
            // Split 7 outputs into two 4-pixel halves [0..3] and [3..6]
            T m0 = srow[a + 3];
            for (int d = a + 4; d <= b; ++d) m0 = OP(m0, srow[d]);
            T p0 = srow[a + 0], p1 = srow[a + 1], p2 = srow[a + 2];
            T q1 = srow[b + 1], q2 = srow[b + 2], q3 = srow[b + 3];
            T l2 = OP(p2, m0), l1 = OP(p1, l2);
            T r1 = OP(m0, q1), r2 = OP(r1, q2);
            acc[0] = OP(acc[0], OP(p0, l1));
            acc[1] = OP(acc[1], OP(l1, q1));
            acc[2] = OP(acc[2], OP(l2, r2));
            acc[3] = OP(acc[3], OP(r2, q3));

            T m1 = srow[a + 6];
            for (int d = a + 7; d <= b + 3; ++d) m1 = OP(m1, srow[d]);
            T u1 = srow[a + 4], u2 = srow[a + 5];
            T v1 = srow[b + 4], v2 = srow[b + 5], v3 = srow[b + 6];
            T ul2 = OP(u2, m1), ul1 = OP(u1, ul2);
            T vr1 = OP(m1, v1), vr2 = OP(vr1, v2);
            acc[4] = OP(acc[4], OP(ul1, v1));
            acc[5] = OP(acc[5], OP(ul2, vr2));
            acc[6] = OP(acc[6], OP(vr2, v3));
        }} else if (len == 3) {{
            T s0 = srow[a + 0], s1 = srow[a + 1], s2 = srow[a + 2];
            T s3 = srow[a + 3], s4 = srow[a + 4], s5 = srow[a + 5];
            T s6 = srow[a + 6], s7 = srow[a + 7], s8 = srow[a + 8];
            T m12 = OP(s1, s2), m23 = OP(s2, s3), m34 = OP(s3, s4);
            T m45 = OP(s4, s5), m56 = OP(s5, s6), m67 = OP(s6, s7);
            acc[0] = OP(acc[0], OP(s0, m12));
            acc[1] = OP(acc[1], OP(m12, s3));
            acc[2] = OP(acc[2], OP(m23, s4));
            acc[3] = OP(acc[3], OP(m34, s5));
            acc[4] = OP(acc[4], OP(m45, s6));
            acc[5] = OP(acc[5], OP(m56, s7));
            acc[6] = OP(acc[6], OP(m67, s8));
        }} else if (len == 2) {{
            T prev = srow[a + 0];
            #pragma unroll
            for (int p = 0; p < 7; ++p) {{
                T cur = srow[a + p + 1];
                acc[p] = OP(acc[p], OP(prev, cur));
                prev = cur;
            }}
        }} else {{
            #pragma unroll
            for (int p = 0; p < 7; ++p) {{
                acc[p] = OP(acc[p], srow[a + p]);
            }}
        }}
        {early_exit}
    }}

    T* row_out = dst + (long long)oy * W;
    if (ox + 7 <= W) {{
        #pragma unroll
        for (int p = 0; p < 7; ++p) {{
            row_out[ox + p] = acc[p];
        }}
    }} else {{
        #pragma unroll
        for (int p = 0; p < 7; ++p) {{
            if (ox + p < W) row_out[ox + p] = acc[p];
        }}
    }}
}}
"""
    return cupy.RawKernel(code, "rle_2d_kernel")


def _can_use_rle_2d(input, host_footprint, offsets, mode, cval):
    """Cheap pre-check before allocating an output array."""
    if (
        input.ndim != 2
        or host_footprint is None
        or host_footprint.ndim != 2
        or input.size == 0
        or not input.flags.c_contiguous
        or mode not in _SUPPORTED_MODES
    ):
        return False
    kh, kw = host_footprint.shape
    if kh * kw < 25 or kh > 255 or kw > 511:
        return False
    dtype = input.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return False
    off_y, off_x = int(offsets[0]), int(offsets[1])
    if off_y < 0 or off_y >= kh or off_x < 0 or off_x >= kw:
        return False
    tile_x = 16 * 7
    tile_y = 8 if dtype.itemsize == 8 else 16
    smem_need = (tile_y + kh - 1) * (tile_x + kw - 1) * dtype.itemsize
    if smem_need > _MAX_SMEM_BYTES:
        return False
    norm_mode = _normalize_mode(mode)
    if norm_mode == "constant":
        if dtype.kind == "f" and numpy.isnan(float(cval)):
            return False
        if dtype.kind in "iu":
            cval_f = float(cval)
            if numpy.isnan(cval_f) or numpy.isinf(cval_f):
                return False
            info = numpy.iinfo(dtype)
            if cval_f < info.min or cval_f > info.max:
                return False
    return True


def _try_rle_2d_filter(
    input,
    output,
    host_footprint,
    offsets,
    mode,
    cval,
    func,
):
    """Try running a 2D non-separable min/max filter via shared-memory RLE.

    Returns ``True`` if executed, ``False`` to fall back to the general path.
    """
    if (
        not _can_use_rle_2d(input, host_footprint, offsets, mode, cval)
        or not output.flags.c_contiguous
        or input.dtype != output.dtype
    ):
        return False

    kh, kw = host_footprint.shape
    dtype = input.dtype
    norm_mode = _normalize_mode(mode)
    H, W = input.shape
    off_y, off_x = int(offsets[0]), int(offsets[1])
    tile_x = 16 * 7  # 112
    tile_y = 8 if dtype.itemsize == 8 else 16
    smem_w = tile_x + kw - 1
    smem_h = tile_y + kh - 1
    smem_bytes = smem_h * smem_w * dtype.itemsize

    is_bool = dtype == numpy.bool_
    intervals = _encode_intervals(host_footprint, sort_longest_first=is_bool)
    if intervals is None:
        return False

    iv_arg = numpy.zeros((), dtype=_IV_STRUCT_DTYPE)
    iv_arg["n"] = len(intervals)
    iv_arg["iv"][: len(intervals)] = intervals

    if is_bool:
        ctype = "unsigned char"
        cval_arg = numpy.uint8(1 if bool(cval) else 0)
    else:
        ctype = _get_typename(dtype)
        cval_arg = dtype.type(cval)

    kernel = _get_rle_2d_kernel(ctype, is_bool, norm_mode, func, tile_y)
    grid = ((W + tile_x - 1) // tile_x, (H + tile_y - 1) // tile_y)
    kernel(
        grid,
        (16, tile_y),
        (
            input,
            output,
            numpy.int32(H),
            numpy.int32(W),
            numpy.int32(off_y),
            numpy.int32(off_x),
            numpy.int32(smem_h),
            numpy.int32(smem_w),
            cval_arg,
            iv_arg,
        ),
        shared_mem=smem_bytes,
    )
    return True
