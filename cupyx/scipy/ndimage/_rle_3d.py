"""Shared-memory 3D Z-streaming run-length interval min/max kernel for
non-separable 3D footprints.

Encodes any 3D boolean footprint on the host into horizontal X-runs
``(ry, a, b)`` grouped contiguously by Z-slice ``rz`` and passed directly in
CUDA kernel parameter memory (zero GPU allocation, zero H2D copy). Each thread
block computes one 2D output tile ``(TILE_Y, TILE_X)`` at output plane
``oz = blockIdx.z`` while streaming a single 2D shared-memory slab
``(TILE_Y + kh - 1) x (TILE_X + kw - 1)`` per active footprint Z-slice.
Keeping a single output plane per block keeps all ``ITEMS_X = 7`` accumulators
strictly in hardware registers (zero local-memory spills), keeps shared memory
tiny (~15 KB even for ``15x15x15`` ``ball(7)`` in ``float32``), and lets
neighboring ``blockIdx.z`` CTAs reuse input Z-slabs through L2 cache.

Within each slab, each thread computes ``ITEMS_X = 7`` adjacent horizontal
output voxels (odd stride avoids shared-memory bank conflicts for 4-byte types)
using shared interior reductions across every horizontal run. For boolean
inputs, Z-slabs are visited center-outward with longest-run-first ordering and
block-wide early exit once all output lanes saturate.
"""

from __future__ import annotations

import cupy
import numpy
from cupy._core._scalar import get_typename as _get_typename

from ._minmax_1d import _normalize_mode, _op_code
from ._rle_2d import (
    _SUPPORTED_DTYPES,
    _SUPPORTED_MODES,
    _coord_map_code,
)

_MAX_KD = 63
_MAX_IV = 768
_MAX_SMEM_BYTES = 48 * 1024

# 4 + 64*2 + 768*4 = 3204 bytes (< 4096-byte universal CUDA parameter limit)
_IV_3D_STRUCT_DTYPE = numpy.dtype(
    [
        ("kd", numpy.int32),
        ("slice_off", numpy.uint16, (_MAX_KD + 1,)),
        ("iv", numpy.uint32, (_MAX_IV,)),
    ],
    align=True,
)


def _encode_intervals_3d(host_fp, sort_longest_first=False):
    """Extract horizontal True runs ``(ry, a, b)`` grouped by ``rz``.

    Each entry is packed into a ``uint32`` as ``(ry << 20) | (a << 10) | b``.
    Returns ``(slice_off, packed)`` or ``None`` if the footprint exceeds
    parameter-buffer limits or is empty.
    """
    kd, kh, kw = host_fp.shape
    if kd > _MAX_KD or kh > 255 or kw > 511:
        return None
    padded = numpy.zeros((kd, kh, kw + 2), dtype=numpy.int8)
    padded[:, :, 1:-1] = host_fp
    diff = padded[:, :, 1:] - padded[:, :, :-1]
    sz, sy, sx = numpy.nonzero(diff == 1)
    if sz.size == 0 or sz.size > _MAX_IV:
        return None
    _, _, ex = numpy.nonzero(diff == -1)
    ex = ex - 1

    packed = (
        (sy.astype(numpy.uint32) << 20)
        | (sx.astype(numpy.uint32) << 10)
        | ex.astype(numpy.uint32)
    )
    counts = numpy.bincount(sz, minlength=kd)
    slice_off = numpy.zeros(kd + 1, dtype=numpy.uint16)
    numpy.cumsum(counts, out=slice_off[1:])

    if sort_longest_first and packed.size > 1:
        lengths = ex - sx
        for rz in range(kd):
            s0 = int(slice_off[rz])
            s1 = int(slice_off[rz + 1])
            if s1 - s0 > 1:
                order = numpy.argsort(-lengths[s0:s1], kind="stable")
                packed[s0:s1] = packed[s0:s1][order]

    return slice_off, packed


@cupy._util.memoize(for_each_device=True)
def _get_rle_3d_kernel(ctype, is_bool, mode, func, tile_y):
    if is_bool:
        op_expr = "(a & b)" if func == "min" else "(a | b)"
        init_val = "1" if func == "min" else "0"
        if func == "min":
            sat_cond = (
                "!(acc[0] | acc[1] | acc[2] | acc[3] | "
                "acc[4] | acc[5] | acc[6])"
            )
        else:
            sat_cond = (
                "(acc[0] & acc[1] & acc[2] & acc[3] "
                "& acc[4] & acc[5] & acc[6])"
            )
    else:
        op_expr = _op_code(ctype, func)
        init_val = ""
        sat_cond = ""

    coord_fn = _coord_map_code(mode)
    if mode == "constant":
        load_slab_body = """
        const T* slice_in = src + (long long)gz * stride_z;
        for (int sy = ly; sy < smem_h; sy += LOAD_ROWS) {
            const int gy = by - off_y + sy;
            T* srow = smem + sy * smem_w;
            if (gy >= 0 && gy < H) {
                const T* row_in = slice_in + (long long)gy * W;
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
        if is_bool:
            oob_z_branch = f"""
        if (gz < 0 || gz >= D) {{
            if (!done) {{
                #pragma unroll
                for (int p = 0; p < 7; ++p) acc[p] = OP(acc[p], cval);
                if ({sat_cond}) done = 1;
            }}
            continue;
        }}
"""
        else:
            oob_z_branch = """
        if (gz < 0 || gz >= D) {
            if (in_xy) {
                if (!inited) {
                    #pragma unroll
                    for (int p = 0; p < 7; ++p) acc[p] = cval;
                    inited = true;
                } else {
                    #pragma unroll
                    for (int p = 0; p < 7; ++p) acc[p] = OP(acc[p], cval);
                }
            }
            continue;
        }
"""
    else:
        load_slab_body = """
        const int mz = (gz >= 0 && gz < D) ? gz : map_coord(gz, D);
        const T* slice_in = src + (long long)mz * stride_z;
        for (int sy = ly; sy < smem_h; sy += LOAD_ROWS) {
            const int gy = by - off_y + sy;
            const int my = (gy >= 0 && gy < H) ? gy : map_coord(gy, H);
            const T* row_in = slice_in + (long long)my * W;
            T* srow = smem + sy * smem_w;
            for (int sx = lx; sx < smem_w; sx += 32) {
                const int gx = bx - off_x + sx;
                const int mx = (gx >= 0 && gx < W) ? gx : map_coord(gx, W);
                srow[sx] = row_in[mx];
            }
        }
"""
        oob_z_branch = ""

    if is_bool:
        init_acc_code = f"""
    int done = in_xy ? 0 : 1;
    #pragma unroll
    for (int p = 0; p < 7; ++p) {{
        acc[p] = (T){init_val};
    }}
"""
        step_to_rz = """
        const int mid = (kd - 1) >> 1;
        const int delta = (step + 1) >> 1;
        const int rz = (step == 0)
            ? mid
            : ((step & 1) ? (mid + delta) : (mid - delta));
"""
        compute_guard = "if (!done)"
        init_check = ""
        run_early_exit = f"if ({sat_cond}) {{ done = 1; break; }}"
        end_slab_sync = "if (__syncthreads_and(done)) break;"
    else:
        init_acc_code = "    bool inited = false;"
        step_to_rz = "        const int rz = step;"
        compute_guard = "if (in_xy)"
        init_check = """
            if (!inited) {
                const unsigned int first_iv = buf.iv[s0];
                const int ry0 = (int)(first_iv >> 20);
                const int a0 = (int)((first_iv >> 10) & 0x3FFu);
                const T* srow0 = smem + (ty + ry0) * smem_w + x0;
                #pragma unroll
                for (int p = 0; p < 7; ++p) {
                    acc[p] = srow0[a0 + p];
                }
                inited = true;
            }
"""
        run_early_exit = ""
        end_slab_sync = "__syncthreads();"

    code = f"""
typedef {ctype} T;
#define BLOCK_X 16
#define ITEMS_X 7
#define TILE_X (BLOCK_X * ITEMS_X)
#define TILE_Y {tile_y}
#define LOAD_ROWS ((BLOCK_X * TILE_Y) / 32)
#define MAX_KD {_MAX_KD}
#define MAX_IV {_MAX_IV}

struct IvBuf3D {{
    int kd;
    unsigned short slice_off[MAX_KD + 1];
    unsigned int iv[MAX_IV];
}};

__device__ __forceinline__ T OP(T a, T b) {{
    return {op_expr};
}}

{coord_fn}

extern "C" __global__ void rle_3d_kernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int D,
    int H,
    int W,
    int off_z,
    int off_y,
    int off_x,
    int smem_h,
    int smem_w,
    T cval,
    IvBuf3D buf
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
    const int oz = blockIdx.z;

    const int oy = by + ty;
    const int ox = bx + tx * ITEMS_X;
    const bool in_xy = (oy < H && ox < W);
    const int x0 = tx * ITEMS_X;
    const long long stride_z = (long long)H * W;

    T acc[7];
{init_acc_code}

    const int kd = buf.kd;
    for (int step = 0; step < kd; ++step) {{
{step_to_rz}
        const int s0 = (int)buf.slice_off[rz];
        const int s1 = (int)buf.slice_off[rz + 1];
        if (s0 >= s1) continue;

        const int gz = oz - off_z + rz;
{oob_z_branch}
        // 32-wide warp-coalesced 2D slab load into shared memory
{load_slab_body}
        __syncthreads();

        {compute_guard} {{
{init_check}
            for (int i = s0; i < s1; ++i) {{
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
                    T s0v = srow[a + 0], s1v = srow[a + 1], s2v = srow[a + 2];
                    T s3v = srow[a + 3], s4v = srow[a + 4], s5v = srow[a + 5];
                    T s6v = srow[a + 6], s7v = srow[a + 7], s8v = srow[a + 8];
                    T m12 = OP(s1v, s2v), m23 = OP(s2v, s3v);
                    T m34 = OP(s3v, s4v), m45 = OP(s4v, s5v);
                    T m56 = OP(s5v, s6v), m67 = OP(s6v, s7v);
                    acc[0] = OP(acc[0], OP(s0v, m12));
                    acc[1] = OP(acc[1], OP(m12, s3v));
                    acc[2] = OP(acc[2], OP(m23, s4v));
                    acc[3] = OP(acc[3], OP(m34, s5v));
                    acc[4] = OP(acc[4], OP(m45, s6v));
                    acc[5] = OP(acc[5], OP(m56, s7v));
                    acc[6] = OP(acc[6], OP(m67, s8v));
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
                {run_early_exit}
            }}
        }}
        {end_slab_sync}
    }}

    if (!in_xy) return;
    T* row_out = dst + (long long)oz * stride_z + (long long)oy * W;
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
    return cupy.RawKernel(code, "rle_3d_kernel")


def _can_use_rle_3d(input, host_footprint, offsets, mode, cval):
    """Cheap pre-check before allocating an output array."""
    if (
        input.ndim != 3
        or host_footprint is None
        or host_footprint.ndim != 3
        or input.size == 0
        or not input.flags.c_contiguous
        or mode not in _SUPPORTED_MODES
    ):
        return False
    kd, kh, kw = host_footprint.shape
    if kd * kh * kw < 27 or kd > _MAX_KD or kh > 255 or kw > 511:
        return False
    dtype = input.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return False
    off_z, off_y, off_x = int(offsets[0]), int(offsets[1]), int(offsets[2])
    if (
        off_z < 0
        or off_z >= kd
        or off_y < 0
        or off_y >= kh
        or off_x < 0
        or off_x >= kw
    ):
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


def _try_rle_3d_filter(
    input,
    output,
    host_footprint,
    offsets,
    mode,
    cval,
    func,
):
    """Try running a 3D non-separable min/max filter via Z-streaming RLE.

    Returns ``True`` if executed, ``False`` to fall back to the general path.
    """
    if (
        not _can_use_rle_3d(input, host_footprint, offsets, mode, cval)
        or not output.flags.c_contiguous
        or input.dtype != output.dtype
    ):
        return False

    kd, kh, kw = host_footprint.shape
    dtype = input.dtype
    norm_mode = _normalize_mode(mode)
    D, H, W = input.shape
    off_z, off_y, off_x = int(offsets[0]), int(offsets[1]), int(offsets[2])
    tile_x = 16 * 7  # 112
    tile_y = 8 if dtype.itemsize == 8 else 16
    smem_w = tile_x + kw - 1
    smem_h = tile_y + kh - 1
    smem_bytes = smem_h * smem_w * dtype.itemsize

    is_bool = dtype == numpy.bool_
    encoded = _encode_intervals_3d(host_footprint, sort_longest_first=is_bool)
    if encoded is None:
        return False
    slice_off, intervals = encoded

    iv_arg = numpy.zeros((), dtype=_IV_3D_STRUCT_DTYPE)
    iv_arg["kd"] = kd
    iv_arg["slice_off"][: kd + 1] = slice_off
    iv_arg["iv"][: len(intervals)] = intervals

    if is_bool:
        ctype = "unsigned char"
        cval_arg = numpy.uint8(1 if bool(cval) else 0)
    else:
        ctype = _get_typename(dtype)
        cval_arg = dtype.type(cval)

    kernel = _get_rle_3d_kernel(ctype, is_bool, norm_mode, func, tile_y)
    grid = (
        (W + tile_x - 1) // tile_x,
        (H + tile_y - 1) // tile_y,
        D,
    )
    kernel(
        grid,
        (16, tile_y),
        (
            input,
            output,
            numpy.int32(D),
            numpy.int32(H),
            numpy.int32(W),
            numpy.int32(off_z),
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
