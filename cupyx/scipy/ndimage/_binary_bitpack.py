"""Warp-ballot bit-packed 2D and 3D binary morphology kernels.

Packs 32 contiguous boolean pixels along the last axis into a single
``uint32_t`` word via ``__ballot_sync`` and applies up to ``K=10`` (2D 3x3) or
``K=3`` (3D 3x3x3) arbitrary bitmask erosion/dilation steps directly in shared
memory using branchless bitwise shifts and logic operations.
"""

from __future__ import annotations

import cupy
import numpy

_BITPACK_MODES = frozenset(
    {
        "reflect",
        "grid-mirror",
        "nearest",
        "mirror",
        "constant",
        "grid-constant",
    }
)

# 2D: 8 words (256 px) x 32 rows = 8192 outputs/block, up to 10 fused steps.
_TILE_2D_WORDS = 8
_TILE_2D_Y = 32
_MAX_K_2D = 10

# 3D: 6 words (192 px) x 8 rows x 4 slices = 6144 outputs/block, <= 3 steps.
_TILE_3D_WORDS = 6
_TILE_3D_Y = 8
_TILE_3D_Z = 4
_MAX_K_3D = 3


def _normalize_mode(mode):
    if mode == "grid-mirror":
        return "reflect"
    if mode == "grid-constant":
        return "constant"
    return mode


def _row_shift_helpers(mode):
    """Return C++ device helper computing masked 3-tap horizontal bit-word."""
    if mode == "constant":
        left_edge = "lb = cval_bit;"
        right_edge = "rb = cval_bit;"
    elif mode in ("reflect", "nearest"):
        left_edge = "lb = cur & 1u;"
        right_edge = "rb = (cur >> last_bit) & 1u;"
    elif mode == "mirror":
        left_edge = "lb = (cur >> 1) & 1u;"
        right_edge = """
        if (last_bit > 0) {
            rb = (cur >> (last_bit - 1)) & 1u;
        } else {
            rb = (wi > 0) ? ((rowp[wi - 1] >> 31) & 1u) : 0u;
        }"""
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return f"""
__device__ __forceinline__ unsigned int row_bitop3(
    const unsigned int* __restrict__ rowp,
    int wi,
    int gw,
    int W_words,
    int last_bit,
    unsigned int rm3,
    unsigned int cval_bit,
    bool is_dilation
) {{
    (void)cval_bit;
    const unsigned int cur = rowp[wi];
    unsigned int acc = is_dilation ? 0u : 0xFFFFFFFFu;

    if (rm3 & 2u) {{
        acc = is_dilation ? (acc | cur) : (acc & cur);
    }}
    if (rm3 & 1u) {{
        unsigned int lb;
        if (gw == 0) {{
            {left_edge}
        }} else {{
            lb = (wi > 0) ? ((rowp[wi - 1] >> 31) & 1u) : 0u;
        }}
        const unsigned int lw = (cur << 1) | lb;
        acc = is_dilation ? (acc | lw) : (acc & lw);
    }}
    if (rm3 & 4u) {{
        unsigned int rw;
        if (gw == W_words - 1) {{
            unsigned int rb;
            {right_edge}
            if (last_bit == 31) {{
                rw = (cur >> 1) | (rb << 31);
            }} else {{
                rw = ((cur >> 1) & ~(1u << last_bit)) | (rb << last_bit);
            }}
        }} else {{
            const unsigned int rb =
                (wi + 1 < IN_W_WORDS) ? (rowp[wi + 1] & 1u) : 0u;
            rw = (cur >> 1) | (rb << 31);
        }}
        acc = is_dilation ? (acc | rw) : (acc & rw);
    }}
    return acc;
}}
"""


def _vert_map_code(mode, n_var, lim_var, l_var, d_var):
    if mode in ("reflect", "nearest"):
        return (
            f"({n_var} < 0 || {n_var} >= {lim_var}) "
            f"? {l_var} : ({l_var} + {d_var})"
        )
    if mode == "mirror":
        return (
            f"({n_var} < 0) ? ({l_var} + 1) : "
            f"(({n_var} >= {lim_var}) ? ({l_var} - 1) : ({l_var} + {d_var}))"
        )
    raise ValueError(f"Unsupported mode: {mode}")


@cupy._util.memoize(for_each_device=True)
def _get_bitpack_2d_kernel(mode, is_dilation):
    dil_lit = "true" if is_dilation else "false"
    comb = "|" if is_dilation else "&"
    ident = "0u" if is_dilation else "0xFFFFFFFFu"
    row_helper = _row_shift_helpers(mode)

    if mode == "constant":
        y_row_eval = f"""
                if (ny < 0 || ny >= H) {{
                    const unsigned int cw = cval_bit ? 0xFFFFFFFFu : 0u;
                    acc = acc {comb} cw;
                }} else {{
                    const unsigned int rv = row_bitop3(
                        src + (ly + dy) * IN_W_WORDS,
                        wi, gw, W_words, last_bit, rm, cval_bit, {dil_lit}
                    );
                    acc = acc {comb} rv;
                }}"""
    else:
        nly_expr = _vert_map_code(mode, "ny", "H", "ly", "dy")
        y_row_eval = f"""
                const int nly = {nly_expr};
                const unsigned int rv = row_bitop3(
                    src + nly * IN_W_WORDS,
                    wi, gw, W_words, last_bit, rm, cval_bit, {dil_lit}
                );
                acc = acc {comb} rv;"""

    code = f"""
constexpr int TILE_W_WORDS = {_TILE_2D_WORDS};
constexpr int IN_W_WORDS = TILE_W_WORDS + 2;
constexpr int TILE_Y = {_TILE_2D_Y};

{row_helper}

extern "C" __global__ void bitpack_binary_2d(
    const unsigned char* __restrict__ inp,
    unsigned char* __restrict__ out,
    int H,
    int W,
    int K,
    unsigned long long masks_lo,
    unsigned int masks_hi,
    unsigned int cval_bit
) {{
    const int IN_H = TILE_Y + 2 * K;
    const int plane_words = IN_H * IN_W_WORDS;

    extern __shared__ unsigned int smem[];
    unsigned int* buf0 = smem;
    unsigned int* buf1 = smem + plane_words;

    const int lane = threadIdx.x;  // 0..31
    const int warp = threadIdx.y;  // 0..7
    const int tid = warp * 32 + lane;
    const int nthreads = 256;

    const int W_words = (W + 31) >> 5;
    const int last_bit = (W - 1) & 31;
    const int w0 = blockIdx.x * TILE_W_WORDS;
    const int y0 = blockIdx.y * TILE_Y;

    // Step 0: Coalesced warp-ballot load of IN_H rows x IN_W_WORDS words
    for (int ly = warp; ly < IN_H; ly += 8) {{
        const int gy = y0 - K + ly;
        if (gy < 0 || gy >= H) continue;
        const unsigned char* row_in = inp + (long long)gy * W;
        unsigned int* row_s = buf0 + ly * IN_W_WORDS;
        #pragma unroll
        for (int wi = 0; wi < IN_W_WORDS; ++wi) {{
            const int gw = w0 - 1 + wi;
            if (gw >= 0 && gw < W_words) {{
                const int gx = (gw << 5) + lane;
                const bool v = (gx < W) ? (row_in[gx] != 0) : false;
                const unsigned int word = __ballot_sync(0xFFFFFFFFu, v);
                if (lane == 0) row_s[wi] = word;
            }}
        }}
    }}
    __syncthreads();

    unsigned int* src = buf0;
    unsigned int* dst = buf1;

    // Steps 0 .. K - 1: 1 thread per 32-pixel word
    for (int s = 0; s < K; ++s) {{
        const unsigned int m = (s < 7)
            ? (unsigned int)((masks_lo >> (s * 9)) & 0x1FFu)
            : (unsigned int)((masks_hi >> ((s - 7) * 9)) & 0x1FFu);
        const bool is_last = (s == K - 1);
        const int y_margin = s + 1;
        const int act_h = IN_H - 2 * y_margin;
        const int wi_start = is_last ? 1 : 0;
        const int wi_count = is_last ? TILE_W_WORDS : IN_W_WORDS;
        const int total_words = act_h * wi_count;

        const unsigned int rm0 = m & 7u;
        const unsigned int rm1 = (m >> 3) & 7u;
        const unsigned int rm2 = (m >> 6) & 7u;

        for (int idx = tid; idx < total_words; idx += nthreads) {{
            const int oy = idx / wi_count;
            const int wi = wi_start + (idx - oy * wi_count);
            const int ly = y_margin + oy;
            const int gy = y0 - K + ly;
            const int gw = w0 - 1 + wi;
            if (gy < 0 || gy >= H || gw < 0 || gw >= W_words) continue;

            unsigned int acc = {ident};
            if (rm0) {{
                const int dy = -1;
                const int ny = gy - 1;
                const unsigned int rm = rm0;
                {y_row_eval}
            }}
            if (rm1) {{
                const int dy = 0;
                const int ny = gy;
                const unsigned int rm = rm1;
                {y_row_eval}
            }}
            if (rm2) {{
                const int dy = 1;
                const int ny = gy + 1;
                const unsigned int rm = rm2;
                {y_row_eval}
            }}
            dst[ly * IN_W_WORDS + wi] = acc;
        }}
        __syncthreads();
        if (!is_last) {{
            unsigned int* tmp = src;
            src = dst;
            dst = tmp;
        }}
    }}

    // Coalesced unpack & write output tile from dst[K..K+TILE_Y-1][1..8]
    for (int oy = warp; oy < TILE_Y; oy += 8) {{
        const int gy = y0 + oy;
        if (gy >= H) continue;
        unsigned char* row_out = out + (long long)gy * W;
        const unsigned int* row_d = dst + (K + oy) * IN_W_WORDS;
        #pragma unroll
        for (int w_off = 0; w_off < TILE_W_WORDS; ++w_off) {{
            const int gx = ((w0 + w_off) << 5) + lane;
            if (gx < W) {{
                const unsigned int word = row_d[1 + w_off];
                row_out[gx] = (unsigned char)((word >> lane) & 1u);
            }}
        }}
    }}
}}
"""
    return cupy.RawKernel(code, "bitpack_binary_2d")


@cupy._util.memoize(for_each_device=True)
def _get_bitpack_3d_kernel(mode, is_dilation):
    dil_lit = "true" if is_dilation else "false"
    comb = "|" if is_dilation else "&"
    ident = "0u" if is_dilation else "0xFFFFFFFFu"
    row_helper = _row_shift_helpers(mode)

    if mode == "constant":
        zy_eval = f"""
                    if (nz < 0 || nz >= D || ny < 0 || ny >= H) {{
                        const unsigned int cw = cval_bit ? 0xFFFFFFFFu : 0u;
                        acc = acc {comb} cw;
                    }} else {{
                        const unsigned int rv = row_bitop3(
                            src + ((lz + dz) * IN_Y + (ly + dy)) * IN_W_WORDS,
                            wi, gw, W_words, last_bit, rm, cval_bit, {dil_lit}
                        );
                        acc = acc {comb} rv;
                    }}"""
    else:
        nlz_expr = _vert_map_code(mode, "nz", "D", "lz", "dz")
        nly_expr = _vert_map_code(mode, "ny", "H", "ly", "dy")
        zy_eval = f"""
                    const int nlz = {nlz_expr};
                    const int nly = {nly_expr};
                    const unsigned int rv = row_bitop3(
                        src + (nlz * IN_Y + nly) * IN_W_WORDS,
                        wi, gw, W_words, last_bit, rm, cval_bit, {dil_lit}
                    );
                    acc = acc {comb} rv;"""

    code = f"""
constexpr int TILE_W_WORDS = {_TILE_3D_WORDS};
constexpr int IN_W_WORDS = TILE_W_WORDS + 2;
constexpr int TILE_Y = {_TILE_3D_Y};
constexpr int TILE_Z = {_TILE_3D_Z};

{row_helper}

extern "C" __global__ void bitpack_binary_3d(
    const unsigned char* __restrict__ inp,
    unsigned char* __restrict__ out,
    int D,
    int H,
    int W,
    int K,
    unsigned int m0,
    unsigned int m1,
    unsigned int m2,
    unsigned int cval_bit
) {{
    const int IN_Y = TILE_Y + 2 * K;
    const int IN_Z = TILE_Z + 2 * K;
    const int vol_words = IN_Z * IN_Y * IN_W_WORDS;

    extern __shared__ unsigned int smem[];
    unsigned int* buf0 = smem;
    unsigned int* buf1 = smem + vol_words;

    const int lane = threadIdx.x;  // 0..31
    const int warp = threadIdx.y;  // 0..7
    const int tid = warp * 32 + lane;
    const int nthreads = 256;

    const int W_words = (W + 31) >> 5;
    const int last_bit = (W - 1) & 31;
    const int w0 = blockIdx.x * TILE_W_WORDS;
    const int y0 = blockIdx.y * TILE_Y;
    const int z0 = blockIdx.z * TILE_Z;
    const long long HW = (long long)H * W;

    // Step 0: Coalesced warp-ballot load of IN_Z x IN_Y rows
    const int total_rows = IN_Z * IN_Y;
    for (int r = warp; r < total_rows; r += 8) {{
        const int lz = r / IN_Y;
        const int ly = r - lz * IN_Y;
        const int gz = z0 - K + lz;
        const int gy = y0 - K + ly;
        if (gz < 0 || gz >= D || gy < 0 || gy >= H) continue;
        const unsigned char* row_in =
            inp + (long long)gz * HW + (long long)gy * W;
        unsigned int* row_s = buf0 + r * IN_W_WORDS;
        #pragma unroll
        for (int wi = 0; wi < IN_W_WORDS; ++wi) {{
            const int gw = w0 - 1 + wi;
            if (gw >= 0 && gw < W_words) {{
                const int gx = (gw << 5) + lane;
                const bool v = (gx < W) ? (row_in[gx] != 0) : false;
                const unsigned int word = __ballot_sync(0xFFFFFFFFu, v);
                if (lane == 0) row_s[wi] = word;
            }}
        }}
    }}
    __syncthreads();

    unsigned int* src = buf0;
    unsigned int* dst = buf1;

    for (int s = 0; s < K; ++s) {{
        const unsigned int m = (s == 0) ? m0 : ((s == 1) ? m1 : m2);
        const bool is_last = (s == K - 1);
        const int margin = s + 1;
        const int act_z = IN_Z - 2 * margin;
        const int act_y = IN_Y - 2 * margin;
        const int wi_start = is_last ? 1 : 0;
        const int wi_count = is_last ? TILE_W_WORDS : IN_W_WORDS;
        const int act_yw = act_y * wi_count;
        const int total_words = act_z * act_yw;

        for (int idx = tid; idx < total_words; idx += nthreads) {{
            const int oz = idx / act_yw;
            const int rem = idx - oz * act_yw;
            const int oy = rem / wi_count;
            const int wi = wi_start + (rem - oy * wi_count);
            const int lz = margin + oz;
            const int ly = margin + oy;
            const int gz = z0 - K + lz;
            const int gy = y0 - K + ly;
            const int gw = w0 - 1 + wi;
            if (gz < 0 || gz >= D || gy < 0 || gy >= H ||
                gw < 0 || gw >= W_words) continue;

            unsigned int acc = {ident};
            #pragma unroll
            for (int dz = -1; dz <= 1; ++dz) {{
                const int nz = gz + dz;
                #pragma unroll
                for (int dy = -1; dy <= 1; ++dy) {{
                    const unsigned int rm =
                        (m >> (((dz + 1) * 3 + (dy + 1)) * 3)) & 7u;
                    if (rm) {{
                        const int ny = gy + dy;
                        {zy_eval}
                    }}
                }}
            }}
            dst[(lz * IN_Y + ly) * IN_W_WORDS + wi] = acc;
        }}
        __syncthreads();
        if (!is_last) {{
            unsigned int* tmp = src;
            src = dst;
            dst = tmp;
        }}
    }}

    // Coalesced unpack & write output tile
    const int out_rows = TILE_Z * TILE_Y;
    for (int r = warp; r < out_rows; r += 8) {{
        const int oz = r / TILE_Y;
        const int oy = r - oz * TILE_Y;
        const int gz = z0 + oz;
        const int gy = y0 + oy;
        if (gz >= D || gy >= H) continue;
        unsigned char* row_out = out + (long long)gz * HW + (long long)gy * W;
        const unsigned int* row_d =
            dst + ((K + oz) * IN_Y + (K + oy)) * IN_W_WORDS;
        #pragma unroll
        for (int w_off = 0; w_off < TILE_W_WORDS; ++w_off) {{
            const int gx = ((w0 + w_off) << 5) + lane;
            if (gx < W) {{
                const unsigned int word = row_d[1 + w_off];
                row_out[gx] = (unsigned char)((word >> lane) & 1u);
            }}
        }}
    }}
}}
"""
    return cupy.RawKernel(code, "bitpack_binary_3d")


def _can_use_bitpack(input, output, mode, mask_arg=None):
    """Return True if warp-ballot bit-packed binary morphology is eligible."""
    if cupy.cuda.runtime.is_hip:
        return False
    if mask_arg is not None or input.ndim not in (2, 3) or input.size == 0:
        return False
    if input.dtype != cupy.bool_ or output.dtype != cupy.bool_:
        return False
    if not input.flags.c_contiguous or not output.flags.c_contiguous:
        return False
    if output.shape != input.shape:
        return False
    if mode not in _BITPACK_MODES:
        return False
    if not all(2 <= s < (1 << 30) for s in input.shape):
        return False
    if input.ndim == 2:
        H, W = input.shape
        if (H + _TILE_2D_Y - 1) // _TILE_2D_Y > 65535:
            return False
    else:
        D, H, W = input.shape
        if (H + _TILE_3D_Y - 1) // _TILE_3D_Y > 65535 or (
            D + _TILE_3D_Z - 1
        ) // _TILE_3D_Z > 65535:
            return False
    return True


def _structure_to_mask(structure_shape, all_weights_nonzero, host_structure):
    """Return integer bitmask for a 3x3 (2D) or 3x3x3 (3D) structure."""
    ndim = len(structure_shape)
    if ndim not in (2, 3) or structure_shape != (3,) * ndim:
        return None
    if all_weights_nonzero:
        return (1 << (3**ndim)) - 1
    if host_structure is None:
        return None
    mask = 0
    for idx in numpy.flatnonzero(host_structure.ravel()):
        mask |= 1 << int(idx)
    return mask if mask != 0 else None


def _launch_bitpack_batch(src, dst, masks, mode, border_value, is_dilation):
    """Launch a single bit-packed 2D or 3D pass fusing ``len(masks)`` steps."""
    ndim = src.ndim
    norm_mode = _normalize_mode(mode)
    cval_bit = numpy.uint32(1 if bool(border_value) else 0)
    k = len(masks)

    if ndim == 2:
        H, W = src.shape
        W_words = (W + 31) >> 5
        masks_lo = 0
        masks_hi = 0
        for s, m in enumerate(masks):
            m9 = int(m) & 0x1FF
            if s < 7:
                masks_lo |= m9 << (s * 9)
            else:
                masks_hi |= m9 << ((s - 7) * 9)
        in_h = _TILE_2D_Y + 2 * k
        smem = 2 * in_h * (_TILE_2D_WORDS + 2) * 4
        kernel = _get_bitpack_2d_kernel(norm_mode, bool(is_dilation))
        grid = (
            (W_words + _TILE_2D_WORDS - 1) // _TILE_2D_WORDS,
            (H + _TILE_2D_Y - 1) // _TILE_2D_Y,
            1,
        )
        kernel(
            grid,
            (32, 8, 1),
            (
                src,
                dst,
                numpy.int32(H),
                numpy.int32(W),
                numpy.int32(k),
                numpy.uint64(masks_lo),
                numpy.uint32(masks_hi),
                cval_bit,
            ),
            shared_mem=smem,
        )
    else:
        D, H, W = src.shape
        W_words = (W + 31) >> 5
        m0 = numpy.uint32(masks[0])
        m1 = numpy.uint32(masks[1] if k > 1 else 0)
        m2 = numpy.uint32(masks[2] if k > 2 else 0)
        in_y = _TILE_3D_Y + 2 * k
        in_z = _TILE_3D_Z + 2 * k
        smem = 2 * in_z * in_y * (_TILE_3D_WORDS + 2) * 4
        kernel = _get_bitpack_3d_kernel(norm_mode, bool(is_dilation))
        grid = (
            (W_words + _TILE_3D_WORDS - 1) // _TILE_3D_WORDS,
            (H + _TILE_3D_Y - 1) // _TILE_3D_Y,
            (D + _TILE_3D_Z - 1) // _TILE_3D_Z,
        )
        kernel(
            grid,
            (32, 8, 1),
            (
                src,
                dst,
                numpy.int32(D),
                numpy.int32(H),
                numpy.int32(W),
                numpy.int32(k),
                m0,
                m1,
                m2,
                cval_bit,
            ),
            shared_mem=smem,
        )


def _run_bitpack_sequence(
    input, masks, output, mode, border_value, is_dilation
):
    """Execute a full sequence of 3x3 / 3x3x3 masks via bit-packed batches."""
    max_k = _MAX_K_2D if input.ndim == 2 else _MAX_K_3D
    total = len(masks)
    n_batches = (total + max_k - 1) // max_k
    base, rem = divmod(total, n_batches)

    batches = []
    pos = 0
    for b in range(n_batches):
        sz = base + (1 if b < rem else 0)
        batches.append(masks[pos: pos + sz])
        pos += sz

    if len(batches) == 1:
        _launch_bitpack_batch(
            input, output, batches[0], mode, border_value, is_dilation
        )
        return output

    temp = cupy.empty(output.shape, dtype=output.dtype)
    if len(batches) % 2 == 0:
        src, dst, alt = input, temp, output
    else:
        src, dst, alt = input, output, temp

    for batch in batches:
        _launch_bitpack_batch(src, dst, batch, mode, border_value, is_dilation)
        src = dst
        dst, alt = alt, dst
    return output
