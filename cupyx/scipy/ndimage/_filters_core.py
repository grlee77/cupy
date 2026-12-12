from __future__ import annotations

import warnings

import numpy
import cupy

from cupy_backends.cuda.api import runtime
from cupy import _core
from cupy._core import internal
from cupyx.scipy.ndimage import _util


def _origins_to_offsets(origins, w_shape):
    return tuple(x//2+o for x, o in zip(w_shape, origins))


def _check_size_footprint_structure(ndim, size, footprint, structure,
                                    stacklevel=3, force_footprint=False,
                                    return_host_footprint=False):
    if structure is None and footprint is None:
        if size is None:
            raise RuntimeError("no footprint or filter size provided")
        sizes = _util._fix_sequence_arg(size, ndim, 'size', int)
        if force_footprint:
            res = (None, cupy.ones(sizes, bool), None)
            return (*res, None) if return_host_footprint else res
        res = (sizes, None, None)
        return (*res, None) if return_host_footprint else res
    if size is not None:
        warnings.warn("ignoring size because {} is set".format(
            'structure' if footprint is None else 'footprint'),
            UserWarning, stacklevel=stacklevel+1)

    host_footprint = None
    all_nonzero = False
    if footprint is not None:
        if not (isinstance(footprint, cupy.ndarray)
                and footprint.dtype == bool
                and footprint.flags.c_contiguous):
            footprint = cupy.ascontiguousarray(footprint, dtype=bool)
        any_nonzero, all_nonzero, host_footprint = _util._inspect_footprint(
            footprint)
        if not any_nonzero:
            raise ValueError("all-zero footprint is not supported")

    if structure is None:
        if not force_footprint and all_nonzero:
            if footprint.ndim != ndim:
                raise RuntimeError("size must have length equal to input rank")
            res = (footprint.shape, None, None)
            return (*res, host_footprint) if return_host_footprint else res
        res = (None, footprint, None)
        return (*res, host_footprint) if return_host_footprint else res

    structure = cupy.ascontiguousarray(structure)
    if footprint is None:
        footprint = cupy.ones(structure.shape, bool)
    res = (None, footprint, structure)
    return (*res, host_footprint) if return_host_footprint else res


def _convert_1d_args(ndim, weights, origin, axis):
    if weights.ndim != 1 or weights.size < 1:
        raise RuntimeError('incorrect filter size')
    axis = internal._normalize_axis_index(axis, ndim)
    w_shape = [1]*ndim
    w_shape[axis] = weights.size
    weights = weights.reshape(w_shape)
    origins = [0]*ndim
    origins[axis] = _util._check_origin(origin, weights.size)
    return weights, tuple(origins)


def _check_nd_args(input, weights, mode, origin, wghts_name='filter weights',
                   sizes=None, axes=None, raise_on_zero_size_weight=False):
    axes = _util._check_axes(axes, input.ndim)
    num_axes = len(axes)
    modes = _util._fix_sequence_arg(mode, num_axes, 'origin', str)
    for mode in modes:
        _util._check_mode(mode)
    origins = _util._fix_sequence_arg(origin, num_axes, 'origin', int)
    if isinstance(weights, cupy.ndarray) and num_axes < input.ndim:
        # expand origins ,footprint and structure if num_axes < input.ndim
        weights = _util._expand_footprint(
            input.ndim, axes, weights, footprint_name='weights'
        )
        origins = _util._expand_origin(input.ndim, axes, origins)
        modes = _util._expand_mode(input.ndim, axes, modes)

        # now filter all axes
        axes = tuple(range(input.ndim))
    if weights is not None:
        # Weights must always be less than 2 GiB
        if weights.nbytes >= (1 << 31):
            raise RuntimeError(
                'weights must be 2 GiB or less, use FFTs instead')
        weight_dims = [x for x in weights.shape if x != 0]
        if raise_on_zero_size_weight and any(w == 0 for w in weights.shape):
            raise ValueError('All-zero footprint is not supported')
        if len(weight_dims) != input.ndim:
            raise RuntimeError(f'{wghts_name} array has incorrect shape')
    elif sizes is None:
        raise ValueError('must specify either weights array or sizes')
    else:
        if numpy.isscalar(sizes):
            sizes = (sizes,) * num_axes
        if len(sizes) != num_axes:
            raise ValueError('sizes must match len(axes)')
        weight_dims = sizes
    for origin, width in zip(origins, weight_dims):
        _util._check_origin(origin, width)
    int_type = _util._get_inttype(input)
    return axes, weights, tuple(origins), tuple(modes), int_type


def _run_1d_filters(filters, input, axes, args, output, modes, cval, origin=0):
    """
    Runs a series of 1D filters forming an nd filter. The filters must be a
    list of callables that take input, arg, axis, output, mode, cval, origin.
    The args is a list of values that are passed for the arg value to the
    filter. Individual filters can be None causing that axis to be skipped.
    """
    output = _util._get_output(output, input)
    axes = _util._check_axes(axes, input.ndim)
    num_axes = len(axes)
    modes = _util._fix_sequence_arg(modes, num_axes, 'mode',
                                    _util._check_mode)
    # for filters, "wrap" is a synonym for "grid-wrap".
    modes = ['grid-wrap' if m == 'wrap' else m for m in modes]
    origins = _util._fix_sequence_arg(origin, num_axes, 'origin', int)
    n_filters = sum(filter is not None for filter in filters)
    if n_filters == 0:
        _core.elementwise_copy(input, output)
        return output
    # We can't operate in-place efficiently, so use a 2-buffer system
    temp = _util._get_output(output.dtype, input) if n_filters > 1 else None
    iterator = zip(axes, filters, args, modes, origins)
    # skip any axes where the filter is None
    for (axis, fltr, arg, mode, origin) in iterator:
        if fltr is not None:
            break
    # To avoid need for any additional copies, we have to start with a
    # different output array depending on whether the total number of filters
    # is odd or even.
    if n_filters % 2 == 0:
        fltr(input, arg, axis, temp, mode, cval, origin)
        input = temp
    else:
        fltr(input, arg, axis, output, mode, cval, origin)
        input, output = output, temp
    for (axis, fltr, arg, mode, origin) in iterator:
        if fltr is None:
            continue
        fltr(input, arg, axis, output, mode, cval, origin)
        input, output = output, input
    return input


def _call_kernel(kernel, input, weights, output, structure=None,
                 weights_dtype=numpy.float64, structure_dtype=numpy.float64,
                 extra_args=()):
    """
    Calls a constructed ElementwiseKernel. The kernel must take an input image,
    an optional array of weights, an optional array for the structure, and an
    output array.

    weights and structure can be given as None (structure defaults to None) in
    which case they are not passed to the kernel at all. If the output is given
    as None then it will be allocated in this function.

    This function deals with making sure that the weights and structure are
    contiguous and float64 (or bool for weights that are footprints)*, that the
    output is allocated and appriopately shaped. This also deals with the
    situation that the input and output arrays overlap in memory.

    * weights is always cast to float64 or bool in order to get an output
    compatible with SciPy, though float32 might be sufficient when input dtype
    is low precision. If weights_dtype is passed as weights.dtype then no
    dtype conversion will occur. The input and output are never converted.
    """
    args = [input]
    complex_output = input.dtype.kind == 'c'
    if weights is not None:
        weights = cupy.ascontiguousarray(weights, weights_dtype)
        complex_output = complex_output or weights.dtype.kind == 'c'
        args.append(weights)
    if structure is not None:
        structure = cupy.ascontiguousarray(structure, structure_dtype)
        args.append(structure)
    if extra_args:
        args.extend(extra_args)
    output = _util._get_output(output, input, None, complex_output)
    needs_temp = cupy.shares_memory(output, input, 'MAY_SHARE_BOUNDS')
    if needs_temp:
        output, orig_out = _util._get_output(output.dtype, input, None,
                                             complex_output), output
    args.append(output)
    kernel(*args)
    if needs_temp:
        _core.elementwise_copy(output, orig_out)
        output = orig_out
    return output


if runtime.is_hip:
    includes = r'''
// workaround for HIP: line begins with #include
#include <cupy/math_constants.h>
#include <type_traits>
'''
else:
    includes = r'''
#include <cupy/cuda_workaround.h>  // provide C++ std:: coverage
#include <cupy/math_constants.h>

template<> struct std::is_floating_point<float16> : std::true_type {};
template<> struct std::is_signed<float16> : std::true_type {};
'''


_CAST_FUNCTION = """
// Implements a casting function to make it compatible with scipy
// Use like cast<to_type>(value)
template <class B, class A>
__device__ __forceinline__
typename std::enable_if<(!std::is_floating_point<A>::value
                         || std::is_signed<B>::value), B>::type
cast(A a) { return (B)a; }

template <class B, class A>
__device__ __forceinline__
typename std::enable_if<(std::is_floating_point<A>::value
                         && (!std::is_signed<B>::value)), B>::type
cast(A a) { return (a >= 0) ? (B)a : -(B)(-a); }

template <class T>
__device__ __forceinline__ bool nonzero(T x) { return x != static_cast<T>(0); }
"""


def _generate_nd_kernel(name, pre, found, post, modes, w_shape, int_type,
                        offsets, cval, ctype='X', preamble='', options=(),
                        has_weights=True, has_structure=False, has_mask=False,
                        binary_morphology=False, all_weights_nonzero=False):
    # Currently this code uses CArray for weights but avoids using CArray for
    # the input data and instead does the indexing itself since it is faster.
    # If CArray becomes faster than follow the comments that start with
    # CArray: to switch over to using CArray for the input data as well.

    ndim = len(w_shape)
    in_params = 'raw X x'
    if has_weights:
        in_params += ', raw W w'
    if has_structure:
        in_params += ', raw S s'
    if has_mask:
        in_params += ', raw M mask'
    out_params = 'Y y'

    constant_mode = False
    if isinstance(modes, str):
        modes = 'grid-wrap' if modes == 'wrap' else modes
        modes = (modes,) * ndim
        num_unique_modes = 1
    else:
        modes = tuple('grid-wrap' if m == 'wrap' else m for m in modes)
        num_unique_modes = len(set(modes))
    constant_mode = (num_unique_modes == 1 and modes[0] == 'constant')

    # CArray: remove xstride_{j}=... from string
    size = ('%s xsize_{j} = x.shape()[{j}], ysize_{j} = _raw_y.shape()[{j}]'
            ', xstride_{j} = x.strides()[{j}];' % int_type)
    sizes = [size.format(j=j) for j in range(ndim)]
    inds = _util._generate_indices_ops(ndim, int_type, offsets)
    # CArray: remove expr entirely
    expr = ' + '.join([f'offset_{j}' for j in range(ndim)])

    ws_init = ws_pre = ws_post = ''
    if has_weights or has_structure:
        ws_init = 'int iws = 0;'
        if has_structure:
            ws_pre = 'S sval = s[iws];\n'
        if has_weights:
            ws_pre += 'W wval = w[iws];\n'
            if not all_weights_nonzero:
                ws_pre += 'if (nonzero(wval))'
        ws_post = 'iws++;'

    loops = []
    for j in range(ndim):
        if w_shape[j] == 1:
            # CArray: string becomes 'inds[{j}] = ind_{j};', remove (int_)type
            loops.append(f'{{ {int_type} ix_{j} = ind_{j};')
        else:
            boundary = _util._generate_boundary_condition_ops(
                modes[j], f'ix_{j}', f'xsize_{j}', int_type)
            # CArray: last line of string becomes inds[{j}] = ix_{j};
            loops.append(f'''
    for (int iw_{j} = 0; iw_{j} < {w_shape[j]}; iw_{j}++)
    {{
        {int_type} ix_{j} = ind_{j} + iw_{j};
        {boundary}
            ''')

        loops.append(f'''
        {int_type} offset_{j} = ix_{j} * xstride_{j};
        ''')

    # CArray: string becomes 'x[inds]', no format call needed
    value = f'(*(X*)&data[{expr}])'
    if constant_mode:
        cond = ' || '.join([f'(ix_{j} < 0)' for j in range(ndim)])

    if cval is numpy.nan:
        cval = 'CUDART_NAN'
    elif cval == numpy.inf:
        cval = 'CUDART_INF'
    elif cval == -numpy.inf:
        cval = '-CUDART_INF'

    if binary_morphology:
        found = found.format(cond=cond, value=value)
    else:
        if constant_mode:
            value = f'(({cond}) ? cast<{ctype}>({cval}) : {value})'
        found = found.format(value=value)

    # CArray: replace comment and next line in string with
    #   {type} inds[{ndim}] = {{0}};
    # and add ndim=ndim, type=int_type to format call
    operation = '''
    {sizes}
    {inds}
    // don't use a CArray for indexing (faster to deal with indexing ourselves)
    const unsigned char* data = (const unsigned char*)&x[0];
    {ws_init}
    {pre}
    {loops}
        // inner-most loop
        {ws_pre} {{
            {found}
        }}
        {ws_post}
    {end_loops}
    {post}
    '''.format(sizes='\n'.join(sizes), inds=inds, pre=pre, post=post,
               ws_init=ws_init, ws_pre=ws_pre, ws_post=ws_post,
               loops='\n'.join(loops), found=found, end_loops='}'*ndim)

    # avoid potential hyphen in kernel name
    if num_unique_modes > 1:
        mode_str = '_'.join(m.replace('-', '_') for m in modes)
    else:
        mode_str = modes[0].replace('-', '_')
    name = 'cupyx_scipy_ndimage_{}_{}d_{}_w{}'.format(
        name, ndim, mode_str, '_'.join([f'{x}' for x in w_shape]))
    if all_weights_nonzero:
        name += '_all_nonzero'
    if int_type == 'ptrdiff_t':
        name += '_i64'
    if has_structure:
        name += '_with_structure'
    if has_mask:
        name += '_with_mask'
    preamble = includes + _CAST_FUNCTION + preamble
    return cupy.ElementwiseKernel(in_params, out_params, operation, name,
                                  reduce_dims=False, preamble=preamble,
                                  options=options)


_MAX_BITMASK_FOOTPRINT_SIZE = 32


def _classify_sparse_footprint(host_fp, offsets, skip_center=True):
    """Classify a sparse boolean footprint for specialized kernel generation.

    Returns ``(sparse_key, extra_args)`` or ``None``:
    - ``('cross', shape), ()`` for axis-aligned crosses centered at ``offsets``
    - ``('bitmask', shape), (uint32(fp_mask),)`` for other small sparse
      footprints (``size <= 32``) passed as a register bitmask
    - ``None`` to use the generic ND loop.
    """
    if host_fp is None or host_fp.ndim == 0:
        return None
    cached = _util._cached_host_sparse.get(id(host_fp))
    if cached is not None and cached[0] == offsets:
        return cached[1], ()
    size = host_fp.size
    nnz = int(host_fp.sum())
    if nnz == 0 or nnz == size:
        return None
    ndim = host_fp.ndim
    if ndim >= 2 and bool(host_fp[offsets]):
        expected_cross_nnz = 1 + sum(s - 1 for s in host_fp.shape)
        if nnz == expected_cross_nnz:
            is_cross = True
            for d, s in enumerate(host_fp.shape):
                if s > 1:
                    slc = tuple(
                        slice(None) if j == d else offsets[j]
                        for j in range(ndim)
                    )
                    if not bool(host_fp[slc].all()):
                        is_cross = False
                        break
            if is_cross:
                return ('cross', host_fp.shape), ()

    if size <= _MAX_BITMASK_FOOTPRINT_SIZE:
        raw = host_fp.tobytes()
        mask = 0
        for idx, b in enumerate(raw):
            if b:
                mask |= 1 << idx
        if skip_center:
            center_idx = 0
            for o, s in zip(offsets, host_fp.shape):
                center_idx = center_idx * s + o
            mask &= ~(1 << center_idx)
        return ('bitmask', host_fp.shape), (numpy.uint32(mask),)
    return None


def _generate_sparse_nd_kernel(
    name,
    pre,
    found,
    post,
    modes,
    w_shape,
    int_type,
    offsets,
    cval,
    sparse_key,
    ctype='X',
    preamble='',
    options=(),
    has_mask=False,
    binary_morphology=False,
):
    """Generate weight-free ElementwiseKernel for cross/bitmask footprints."""
    kind, _ = sparse_key
    ndim = len(w_shape)
    in_params = 'raw X x'
    if has_mask:
        in_params += ', raw M mask'
    if kind == 'bitmask':
        in_params += ', uint32 fp_mask'
    out_params = 'Y y'

    if isinstance(modes, str):
        modes = 'grid-wrap' if modes == 'wrap' else modes
        modes = (modes,) * ndim
        num_unique_modes = 1
    else:
        modes = tuple('grid-wrap' if m == 'wrap' else m for m in modes)
        num_unique_modes = len(set(modes))

    size = ('%s xsize_{j} = x.shape()[{j}], ysize_{j} = _raw_y.shape()[{j}]'
            ', xstride_{j} = x.strides()[{j}];' % int_type)
    sizes = [size.format(j=j) for j in range(ndim)]
    inds = _util._generate_indices_ops(ndim, int_type, (0,) * ndim)

    if cval is numpy.nan:
        cval_str = 'CUDART_NAN'
    elif cval == numpy.inf:
        cval_str = 'CUDART_INF'
    elif cval == -numpy.inf:
        cval_str = '-CUDART_INF'
    else:
        cval_str = str(cval)

    def _format_tap(expr, oob_cond=None):
        raw_value = f'(*(X*)&data[{expr}])'
        if binary_morphology:
            cond = oob_cond if oob_cond else 'false'
            return found.format(cond=cond, value=raw_value)
        if oob_cond:
            val_expr = (
                f'(({oob_cond}) ? cast<{ctype}>({cval_str}) : {raw_value})'
            )
        else:
            val_expr = raw_value
        return found.format(value=val_expr)

    cbytes = []
    body_blocks = []
    if kind == 'cross':
        cbytes = [
            f'{int_type} cbyte_{j} = ind_{j} * xstride_{j};'
            for j in range(ndim)
        ]
        cbytes.append(
            f'{int_type} cbyte_all = '
            + ' + '.join(f'cbyte_{j}' for j in range(ndim))
            + ';'
        )
        for d, s in enumerate(w_shape):
            if s <= 1:
                continue
            is_const = modes[d] in ('constant', 'grid-constant')
            boundary_d = (
                ''
                if is_const
                else _util._generate_boundary_condition_ops(
                    modes[d], f'ix_{d}', f'xsize_{d}', int_type
                )
            )
            oob_d = (
                f'(ix_{d} < 0 || ix_{d} >= xsize_{d})' if is_const else None
            )
            tap_d = _format_tap(f'base_{d} + ix_{d} * xstride_{d}', oob_d)
            axis_lines = [
                '{',
                f'    {int_type} base_{d} = cbyte_all - cbyte_{d};',
            ]
            if offsets[d] > 0:
                axis_lines.append(
                    f"""    for (int delta = {-offsets[d]}; delta < 0; """
                    f"""delta++) {{
        {int_type} ix_{d} = ind_{d} + delta;
        {boundary_d}
        {tap_d}
    }}"""
                )
            if offsets[d] + 1 < s:
                axis_lines.append(
                    f"""    for (int delta = 1; delta < {s - offsets[d]}; """
                    f"""delta++) {{
        {int_type} ix_{d} = ind_{d} + delta;
        {boundary_d}
        {tap_d}
    }}"""
                )
            axis_lines.append('}')
            body_blocks.append('\n'.join(axis_lines))
        shape_tag = '_w' + '_'.join(f'{x}' for x in w_shape) + '_sparse_cross'
    elif kind == 'bitmask':
        lines = ['unsigned int iws = 0;']
        oob_terms = []
        expr_terms = []
        for j in range(ndim - 1):
            if w_shape[j] == 1:
                lines.append(
                    f'{{ {int_type} byte_{j} = ind_{j} * xstride_{j};'
                )
                expr_terms.append(f'byte_{j}')
            else:
                is_const = modes[j] in ('constant', 'grid-constant')
                lines.append(
                    f'for (int iw_{j} = 0; iw_{j} < {w_shape[j]}; iw_{j}++) {{'
                )
                lines.append(
                    f'    {int_type} ix_{j} = '
                    f'ind_{j} + (iw_{j} - {offsets[j]});'
                )
                if is_const:
                    lines.append(
                        f'    bool oob_{j} = '
                        f'(ix_{j} < 0 || ix_{j} >= xsize_{j});'
                    )
                    oob_terms.append(f'oob_{j}')
                else:
                    lines.append(
                        _util._generate_boundary_condition_ops(
                            modes[j], f'ix_{j}', f'xsize_{j}', int_type
                        )
                    )
                lines.append(
                    f'    {int_type} byte_{j} = ix_{j} * xstride_{j};'
                )
                expr_terms.append(f'byte_{j}')

        last = ndim - 1
        lines.append(
            f'for (int iw_{last} = 0; '
            f'iw_{last} < {w_shape[last]}; iw_{last}++) {{'
        )
        lines.append('    if (fp_mask & (1u << iws)) {')
        if w_shape[last] == 1:
            expr_terms.append(f'ind_{last} * xstride_{last}')
            oob_cond = ' || '.join(oob_terms) if oob_terms else None
        else:
            is_const = modes[last] in ('constant', 'grid-constant')
            lines.append(
                f'        {int_type} ix_{last} = '
                f'ind_{last} + (iw_{last} - {offsets[last]});'
            )
            if is_const:
                all_oob = oob_terms + [
                    f'(ix_{last} < 0 || ix_{last} >= xsize_{last})'
                ]
                oob_cond = ' || '.join(all_oob)
            else:
                lines.append(
                    _util._generate_boundary_condition_ops(
                        modes[last], f'ix_{last}', f'xsize_{last}', int_type
                    )
                )
                oob_cond = ' || '.join(oob_terms) if oob_terms else None
            expr_terms.append(f'ix_{last} * xstride_{last}')
        lines.append(_format_tap(' + '.join(expr_terms), oob_cond))
        lines.append('    }')
        lines.append('    iws++;')
        lines.append('}' * ndim)
        body_blocks.append('\n'.join(lines))
        shape_tag = '_w' + '_'.join(f'{x}' for x in w_shape) + '_sparse_mask'
    else:
        raise ValueError(f'Unknown sparse_key kind: {kind!r}')

    operation = '''
    {sizes}
    {inds}
    {cbytes}
    // don't use a CArray for indexing (faster to deal with indexing ourselves)
    const unsigned char* data = (const unsigned char*)&x[0];
    {pre}
    {body}
    {post}
    '''.format(
        sizes='\n'.join(sizes),
        inds=inds,
        cbytes='\n'.join(cbytes),
        pre=pre,
        body='\n'.join(body_blocks),
        post=post,
    )

    if num_unique_modes > 1:
        mode_str = '_'.join(m.replace('-', '_') for m in modes)
    else:
        mode_str = modes[0].replace('-', '_')
    name = f'cupyx_scipy_ndimage_{name}_{ndim}d_{mode_str}{shape_tag}'
    if int_type == 'ptrdiff_t':
        name += '_i64'
    if has_mask:
        name += '_with_mask'
    preamble = includes + _CAST_FUNCTION + preamble
    return cupy.ElementwiseKernel(in_params, out_params, operation, name,
                                  reduce_dims=False, preamble=preamble,
                                  options=options)
