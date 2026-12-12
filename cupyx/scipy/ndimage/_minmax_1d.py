"""Shared-memory and van Herk / Gil-Werman (vHGW) 1D min/max filter kernels."""

from __future__ import annotations

import math

import cupy
import numpy

_DTYPE_TO_CTYPE = {
    numpy.dtype(numpy.bool_): "bool",
    numpy.dtype(numpy.int8): "signed char",
    numpy.dtype(numpy.uint8): "unsigned char",
    numpy.dtype(numpy.int16): "short",
    numpy.dtype(numpy.uint16): "unsigned short",
    numpy.dtype(numpy.int32): "int",
    numpy.dtype(numpy.uint32): "unsigned int",
    numpy.dtype(numpy.int64): "long long",
    numpy.dtype(numpy.uint64): "unsigned long long",
    numpy.dtype(numpy.float32): "float",
    numpy.dtype(numpy.float64): "double",
}

# Packed 32-bit SIMD lanes for strided axes (contiguous inner dimension).
# Maps dtype -> (pack_factor, min_expr, max_expr) operating on `unsigned int`.
_STRIDED_SIMD_SPEC = {
    numpy.dtype(numpy.bool_): (4, "(a & b)", "(a | b)"),
    numpy.dtype(numpy.uint8): (4, "__vminu4(a, b)", "__vmaxu4(a, b)"),
    numpy.dtype(numpy.int8): (4, "__vmins4(a, b)", "__vmaxs4(a, b)"),
    numpy.dtype(numpy.uint16): (2, "__vminu2(a, b)", "__vmaxu2(a, b)"),
    numpy.dtype(numpy.int16): (2, "__vmins2(a, b)", "__vmaxs2(a, b)"),
}

_SUPPORTED_MODES = frozenset(
    {
        "reflect",
        "grid-mirror",
        "nearest",
        "mirror",
        "wrap",
        "grid-wrap",
        "constant",
        "grid-constant",
    }
)

# Crossover from direct shared-memory sliding window to O(1) streaming vHGW.
_VHGW_MIN_K_LAST = 33
_VHGW_MIN_K_STRIDED = 33

# Maximum dynamic shared memory per block (48 KiB is guaranteed on all GPUs
# without opt-in attributes).
_MAX_SMEM_BYTES = 48 * 1024


def _normalize_mode(mode):
    if mode == "wrap":
        return "grid-wrap"
    if mode == "grid-mirror":
        return "reflect"
    if mode == "grid-constant":
        return "constant"
    return mode


def _op_code(ctype, func):
    if ctype == "float":
        return "fminf(a, b)" if func == "min" else "fmaxf(a, b)"
    if ctype == "double":
        return "fmin(a, b)" if func == "min" else "fmax(a, b)"
    cmp_op = "<" if func == "min" else ">"
    return f"(a {cmp_op} b) ? a : b"


def _pack_cval_u32(dtype, cval, pack_factor):
    """Broadcast a scalar constant fill value into a packed uint32."""
    val = dtype.type(cval)
    packed = numpy.full(pack_factor, val, dtype=dtype).view(numpy.uint32)[0]
    return numpy.uint32(packed)


def _boundary_load_code(mode):
    if mode == "constant":
        return """
__device__ __forceinline__ T load_1d(
    const T* __restrict__ base,
    int ix,
    int n,
    long long stride,
    T cval
) {
    if (ix < 0 || ix >= n) {
        return cval;
    }
    return base[(long long)ix * stride];
}
"""
    if mode == "reflect":
        idx_body = """
    if (ix < 0 || ix >= n) {
        if (ix < 0) ix = -1 - ix;
        ix %= n * 2;
        int m = 2 * n - 1 - ix;
        ix = (ix < m) ? ix : m;
    }"""
    elif mode == "mirror":
        idx_body = """
    if (ix < 0 || ix >= n) {
        if (n == 1) {
            ix = 0;
        } else {
            if (ix < 0) ix = -ix;
            ix = 1 + (ix - 1) % ((n - 1) * 2);
            int m = 2 * n - 2 - ix;
            ix = (ix < m) ? ix : m;
        }
    }"""
    elif mode == "nearest":
        idx_body = """
    if (ix < 0) ix = 0;
    else if (ix >= n) ix = n - 1;"""
    elif mode == "grid-wrap":
        idx_body = """
    if (ix < 0 || ix >= n) {
        ix %= n;
        if (ix < 0) ix += n;
    }"""
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return f"""
__device__ __forceinline__ T load_1d(
    const T* __restrict__ base,
    int ix,
    int n,
    long long stride,
    T cval
) {{
    (void)cval;
{idx_body}
    return base[(long long)ix * stride];
}}
"""


@cupy._util.memoize(for_each_device=True)
def _get_last_tiled_kernel(ctype, mode, func):
    op_expr = _op_code(ctype, func)
    load_fn = _boundary_load_code(mode)
    code = f"""
typedef {ctype} T;

__device__ __forceinline__ T mm_op(T a, T b) {{
    return {op_expr};
}}
{load_fn}

extern "C" __global__ void minmax1d_last_tiled(
    const T* __restrict__ inp,
    T* __restrict__ out,
    long long rows,
    int cols,
    int K,
    int left,
    T cval
) {{
    constexpr int BLOCK_X = 128;
    constexpr int ITEMS = 4;
    constexpr int TILE_X = BLOCK_X * ITEMS;  // 512 outputs per row per block

    extern __shared__ unsigned char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int x0 = blockIdx.x * TILE_X;
    const int tile_in_x = TILE_X + K - 1;
    T* srow = smem + ty * tile_in_x;

    const bool interior =
        (x0 >= left) && (x0 + TILE_X + (K - 1 - left) <= cols);
    const long long y_stride = (long long)gridDim.y * blockDim.y;

    for (long long row = (long long)blockIdx.y * blockDim.y + ty;
         row < rows;
         row += y_stride) {{
        const T* row_in = inp + row * cols;
        T* row_out = out + row * cols;

        const int base_x = x0 - left;
        if (interior) {{
            for (int i = tx; i < tile_in_x; i += BLOCK_X) {{
                srow[i] = row_in[base_x + i];
            }}
        }} else {{
            for (int i = tx; i < tile_in_x; i += BLOCK_X) {{
                srow[i] = load_1d(row_in, base_x + i, cols, 1, cval);
            }}
        }}
        __syncthreads();

        #pragma unroll
        for (int it = 0; it < ITEMS; ++it) {{
            const int lx = tx + it * BLOCK_X;
            const int gx = x0 + lx;
            if (gx < cols) {{
                T acc = srow[lx];
                for (int k = 1; k < K; ++k) {{
                    acc = mm_op(acc, srow[lx + k]);
                }}
                row_out[gx] = acc;
            }}
        }}
        __syncthreads();
    }}
}}
"""
    return cupy.RawKernel(code, "minmax1d_last_tiled")


@cupy._util.memoize(for_each_device=True)
def _get_last_vhgw_kernel(ctype, mode, func):
    op_expr = _op_code(ctype, func)
    load_fn = _boundary_load_code(mode)
    code = f"""
typedef {ctype} T;

__device__ __forceinline__ T mm_op(T a, T b) {{
    return {op_expr};
}}
{load_fn}

// 1 warp (32 threads) processes 32 consecutive rows across a horizontal chunk
// [x_start, x_end) using coalesced 32x32 shared-memory transpose tiles and
// O(1)-comparison streaming van Herk / Gil-Werman prefix-suffix scans.
extern "C" __global__ void minmax1d_last_vhgw(
    const T* __restrict__ inp,
    T* __restrict__ out,
    long long rows,
    int cols,
    int K,
    int left,
    int chunk_x,
    T cval
) {{
    constexpr int W = 32;
    constexpr int PAD = 33;

    extern __shared__ unsigned char smem_raw[];
    T* in_tile = reinterpret_cast<T*>(smem_raw);
    T* out_tile = in_tile + W * PAD;
    T* buf = out_tile + W * PAD;

    const int lane = threadIdx.x;
    const int x_start = blockIdx.x * chunk_x;
    if (x_start >= cols) return;
    const int x_end = (x_start + chunk_x < cols) ? (x_start + chunk_x) : cols;

    const long long y_stride = (long long)gridDim.y * W;
    for (long long row_base = (long long)blockIdx.y * W;
         row_base < rows;
         row_base += y_stride) {{
        const int r_valid =
            (row_base + W <= rows) ? W : (int)(rows - row_base);

        int in_win = x_start - left;
        int in_pos = W;
        int out_col = x_start;
        int out_pos = 0;

        auto read_next = [&]() -> T {{
            if (in_pos == W) {{
                __syncwarp();
                const int col = in_win + lane;
                const bool in_bounds = (col >= 0 && col < cols);
                for (int r = 0; r < r_valid; ++r) {{
                    const T* row_in = inp + (row_base + r) * cols;
                    in_tile[r * PAD + lane] = in_bounds
                        ? row_in[col]
                        : load_1d(row_in, col, cols, 1, cval);
                }}
                __syncwarp();
                in_win += W;
                in_pos = 0;
            }}
            return in_tile[lane * PAD + (in_pos++)];
        }};

        auto flush_out = [&]() {{
            if (out_pos == 0) return;
            __syncwarp();
            if (lane < out_pos) {{
                const int col = out_col + lane;
                for (int r = 0; r < r_valid; ++r) {{
                    out[(row_base + r) * cols + col] =
                        out_tile[r * PAD + lane];
                }}
            }}
            __syncwarp();
            out_col += out_pos;
            out_pos = 0;
        }};

        auto write_next = [&](T val) {{
            out_tile[lane * PAD + (out_pos++)] = val;
            if (out_pos == W) {{
                flush_out();
            }}
        }};

        for (int j = 0; j < K; ++j) {{
            buf[j * W + lane] = read_next();
        }}

        int x0 = x_start;
        while (x0 < x_end) {{
            for (int j = K - 2; j >= 0; --j) {{
                buf[j * W + lane] = mm_op(
                    buf[j * W + lane], buf[(j + 1) * W + lane]
                );
            }}
            write_next(buf[lane]);

            const int rem = x_end - (x0 + 1);
            if (rem <= 0) break;
            const int steps = (rem < K - 1) ? rem : (K - 1);
            T pref;
            for (int j = 0; j < steps; ++j) {{
                T v = read_next();
                pref = (j == 0) ? v : mm_op(pref, v);
                buf[j * W + lane] = v;
                write_next(mm_op(buf[(j + 1) * W + lane], pref));
            }}
            if (x0 + K < x_end) {{
                buf[(K - 1) * W + lane] = read_next();
            }}
            x0 += K;
        }}
        flush_out();
    }}
}}
"""
    return cupy.RawKernel(code, "minmax1d_last_vhgw")


@cupy._util.memoize(for_each_device=True)
def _get_strided_tiled_kernel(ctype, mode, op_expr):
    load_fn = _boundary_load_code(mode)
    code = f"""
typedef {ctype} T;

__device__ __forceinline__ T mm_op(T a, T b) {{
    return {op_expr};
}}
{load_fn}

extern "C" __global__ void minmax1d_strided_tiled(
    const T* __restrict__ inp,
    T* __restrict__ out,
    long long outer,
    int length,
    long long inner,
    int K,
    int left,
    T cval
) {{
    constexpr int BLOCK_X = 32;
    constexpr int BLOCK_Y = 8;
    constexpr int STEPS_Y = 4;
    constexpr int TILE_Y = BLOCK_Y * STEPS_Y;

    extern __shared__ unsigned char smem_raw[];
    T* smem = reinterpret_cast<T*>(smem_raw);

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const long long x = (long long)blockIdx.x * BLOCK_X + tx;
    const bool valid_x = (x < inner);
    const int tile_in_y = TILE_Y + K - 1;
    const long long slice_stride = (long long)length * inner;

    for (long long o = blockIdx.z; o < outer; o += gridDim.z) {{
        const T* col_in = inp + o * slice_stride + x;
        T* col_out = out + o * slice_stride + x;

        for (int y0 = blockIdx.y * TILE_Y; y0 < length;
             y0 += gridDim.y * TILE_Y) {{
            if (valid_x) {{
                const bool interior =
                    (y0 >= left) && (y0 + TILE_Y + (K - 1 - left) <= length);
                const int base_y = y0 - left;
                if (interior) {{
                    for (int iy = ty; iy < tile_in_y; iy += BLOCK_Y) {{
                        smem[iy * BLOCK_X + tx] =
                            col_in[(long long)(base_y + iy) * inner];
                    }}
                }} else {{
                    for (int iy = ty; iy < tile_in_y; iy += BLOCK_Y) {{
                        smem[iy * BLOCK_X + tx] =
                            load_1d(col_in, base_y + iy, length, inner, cval);
                    }}
                }}
            }}
            __syncthreads();

            if (valid_x) {{
                #pragma unroll
                for (int s = 0; s < STEPS_Y; ++s) {{
                    const int ly = ty + s * BLOCK_Y;
                    const int gy = y0 + ly;
                    if (gy < length) {{
                        T acc = smem[ly * BLOCK_X + tx];
                        for (int k = 1; k < K; ++k) {{
                            acc = mm_op(acc, smem[(ly + k) * BLOCK_X + tx]);
                        }}
                        col_out[(long long)gy * inner] = acc;
                    }}
                }}
            }}
            __syncthreads();
        }}
    }}
}}
"""
    return cupy.RawKernel(code, "minmax1d_strided_tiled")


@cupy._util.memoize(for_each_device=True)
def _get_strided_vhgw_kernel(ctype, mode, op_expr):
    load_fn = _boundary_load_code(mode)
    code = f"""
typedef {ctype} T;

__device__ __forceinline__ T mm_op(T a, T b) {{
    return {op_expr};
}}
{load_fn}

// Coalesced vertical/strided streaming vHGW: each thread owns a column (o, x)
// (or 2/4 SIMD-packed columns) with a single K-element suffix buffer in
// buf[K][32] — zero bank conflicts and zero synchronization barriers.
extern "C" __global__ void minmax1d_strided_vhgw(
    const T* __restrict__ inp,
    T* __restrict__ out,
    long long outer,
    int length,
    long long inner,
    int K,
    int left,
    int chunk_y,
    T cval
) {{
    constexpr int W = 32;
    extern __shared__ unsigned char smem_raw[];
    T* buf = reinterpret_cast<T*>(smem_raw);

    const int tx = threadIdx.x;
    const long long x = (long long)blockIdx.x * W + tx;
    if (x >= inner) return;

    const long long slice_stride = (long long)length * inner;

    for (long long o = blockIdx.z; o < outer; o += gridDim.z) {{
        const T* col_in = inp + o * slice_stride + x;
        T* col_out = out + o * slice_stride + x;

        for (int y_start = blockIdx.y * chunk_y;
             y_start < length;
             y_start += gridDim.y * chunk_y) {{
            const int y_end =
                (y_start + chunk_y < length) ? (y_start + chunk_y) : length;

            const int first_in = y_start - left;
            const int last_in = y_end - 1 - left + K - 1;
            const bool interior = (first_in >= 0) && (last_in < length);

            auto rd = [&](int iy) -> T {{
                return interior
                    ? col_in[(long long)iy * inner]
                    : load_1d(col_in, iy, length, inner, cval);
            }};

            for (int j = 0; j < K; ++j) {{
                buf[j * W + tx] = rd(y_start - left + j);
            }}

            int y0 = y_start;
            while (y0 < y_end) {{
                for (int j = K - 2; j >= 0; --j) {{
                    buf[j * W + tx] = mm_op(
                        buf[j * W + tx], buf[(j + 1) * W + tx]
                    );
                }}
                col_out[(long long)y0 * inner] = buf[tx];

                const int rem = y_end - (y0 + 1);
                if (rem <= 0) break;
                const int steps = (rem < K - 1) ? rem : (K - 1);
                T pref;
                for (int j = 0; j < steps; ++j) {{
                    T v = rd(y0 - left + K + j);
                    pref = (j == 0) ? v : mm_op(pref, v);
                    buf[j * W + tx] = v;
                    col_out[(long long)(y0 + 1 + j) * inner] = mm_op(
                        buf[(j + 1) * W + tx], pref
                    );
                }}
                if (y0 + K < y_end) {{
                    buf[(K - 1) * W + tx] = rd(y0 - left + 2 * K - 1);
                }}
                y0 += K;
            }}
        }}
    }}
}}
"""
    return cupy.RawKernel(code, "minmax1d_strided_vhgw")


def _can_use_fast_1d(input, size, axis, output, mode, cval, use_double):
    """Return True if fast shared-memory / vHGW 1D min/max can run safely."""
    if use_double or size < 2 or input.size == 0:
        return False
    if not input.flags.c_contiguous:
        return False
    if input.dtype not in _DTYPE_TO_CTYPE:
        return False
    if mode not in _SUPPORTED_MODES:
        return False
    if mode in ("constant", "grid-constant"):
        cval_f = float(cval)
        if numpy.isnan(cval_f):
            return False
    if isinstance(output, cupy.ndarray):
        if (
            output.shape != input.shape
            or output.dtype != input.dtype
            or not output.flags.c_contiguous
            or cupy.shares_memory(input, output, "MAY_SHARE_BOUNDS")
        ):
            return False
    elif output is not None:
        if cupy.dtype(output) != input.dtype:
            return False
    if input.shape[axis] >= (1 << 30):
        return False
    return True


def _shmem_min_or_max_1d(input, size, axis, output, mode, cval, origin, func):
    """Execute 1D minimum/maximum filter via shared-memory or vHGW kernels.

    Caller must ensure ``_can_use_fast_1d(...)`` returned ``True``.
    Returns ``None`` if shared memory limits are exceeded so the caller can
    fall back to the general elementwise kernel.
    """
    if not isinstance(output, cupy.ndarray):
        output = cupy.empty(input.shape, dtype=input.dtype)

    dtype = input.dtype
    ctype = _DTYPE_TO_CTYPE[dtype]
    itemsize = dtype.itemsize
    norm_mode = _normalize_mode(mode)
    left = size // 2 + origin
    cval_typed = dtype.type(cval) if norm_mode == "constant" else dtype.type(0)

    outer = math.prod(input.shape[:axis])
    length = input.shape[axis]
    inner = math.prod(input.shape[axis + 1:])

    if inner == 1:
        rows = outer
        cols = length
        vhgw_smem = (2 * 32 * 33 + 32 * size) * itemsize
        if (
            size >= _VHGW_MIN_K_LAST
            and rows >= 16
            and vhgw_smem <= _MAX_SMEM_BYTES
        ):
            kernel = _get_last_vhgw_kernel(ctype, norm_mode, func)
            chunk_x = max(128, ((256 + size - 1) // size) * size)
            grid_x = (cols + chunk_x - 1) // chunk_x
            grid_y = min((rows + 31) // 32, 65535)
            kernel(
                (grid_x, grid_y, 1),
                (32, 1, 1),
                (
                    input,
                    output,
                    numpy.int64(rows),
                    numpy.int32(cols),
                    numpy.int32(size),
                    numpy.int32(left),
                    numpy.int32(chunk_x),
                    cval_typed,
                ),
                shared_mem=vhgw_smem,
            )
            return output

        tiled_smem = 2 * (512 + size - 1) * itemsize
        if tiled_smem <= _MAX_SMEM_BYTES:
            kernel = _get_last_tiled_kernel(ctype, norm_mode, func)
            grid_x = (cols + 511) // 512
            grid_y = min((rows + 1) // 2, 65535)
            kernel(
                (grid_x, grid_y, 1),
                (128, 2, 1),
                (
                    input,
                    output,
                    numpy.int64(rows),
                    numpy.int32(cols),
                    numpy.int32(size),
                    numpy.int32(left),
                    cval_typed,
                ),
                shared_mem=tiled_smem,
            )
            return output
        return None

    # Strided non-last axis view: (outer, length, inner).
    # Pack 4x (1-byte) or 2x (2-byte) contiguous inner columns into 32-bit
    # SIMD lanes when aligned and evenly divisible.
    simd = (
        None if cupy.cuda.runtime.is_hip else _STRIDED_SIMD_SPEC.get(dtype)
    )
    if (
        simd is not None
        and inner % simd[0] == 0
        and input.data.ptr % 4 == 0
        and output.data.ptr % 4 == 0
    ):
        pack_factor, min_expr, max_expr = simd
        s_ctype = "unsigned int"
        s_op = min_expr if func == "min" else max_expr
        s_itemsize = 4
        s_inner = inner // pack_factor
        s_cval = (
            _pack_cval_u32(dtype, cval, pack_factor)
            if norm_mode == "constant"
            else numpy.uint32(0)
        )
    else:
        s_ctype = ctype
        s_op = _op_code(ctype, func)
        s_itemsize = itemsize
        s_inner = inner
        s_cval = cval_typed

    vhgw_smem = 32 * size * s_itemsize
    if size >= _VHGW_MIN_K_STRIDED and vhgw_smem <= _MAX_SMEM_BYTES:
        kernel = _get_strided_vhgw_kernel(s_ctype, norm_mode, s_op)
        chunk_y = max(64, ((128 + size - 1) // size) * size)
        grid_x = (s_inner + 31) // 32
        grid_y = min((length + chunk_y - 1) // chunk_y, 65535)
        grid_z = min(outer, 65535)
        kernel(
            (grid_x, grid_y, grid_z),
            (32, 1, 1),
            (
                input,
                output,
                numpy.int64(outer),
                numpy.int32(length),
                numpy.int64(s_inner),
                numpy.int32(size),
                numpy.int32(left),
                numpy.int32(chunk_y),
                s_cval,
            ),
            shared_mem=vhgw_smem,
        )
        return output

    tiled_smem = (32 + size - 1) * 32 * s_itemsize
    if tiled_smem <= _MAX_SMEM_BYTES:
        kernel = _get_strided_tiled_kernel(s_ctype, norm_mode, s_op)
        grid_x = (s_inner + 31) // 32
        grid_y = min((length + 31) // 32, 65535)
        grid_z = min(outer, 65535)
        kernel(
            (grid_x, grid_y, grid_z),
            (32, 8, 1),
            (
                input,
                output,
                numpy.int64(outer),
                numpy.int32(length),
                numpy.int64(s_inner),
                numpy.int32(size),
                numpy.int32(left),
                s_cval,
            ),
            shared_mem=tiled_smem,
        )
        return output
    return None
