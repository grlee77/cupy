from __future__ import annotations

import operator
import threading
import warnings
from collections.abc import Iterable

import cupy
import numpy
from cupy import AxisError

_SMALL_FOOTPRINT_SYNC_LIMIT = 32768
_MAX_PERMANENT_DEFAULT_RANK = 4
# id(array) -> (any_nonzero, all_nonzero, host_bool_ndarray) for immutable
# permanent default structures.
_cached_footprint_host: dict[int, tuple[bool, bool, numpy.ndarray]] = {}
# Per-device permanent (non-evicting) default connectivity-1 cross structures
# for rank 1..4 (120 B/device total), safe for CUDA Graph capture & replay.
_permanent_default_structures: dict[tuple[int, int], cupy.ndarray] = {}
_permanent_default_lock = threading.Lock()
# id(host_bool_ndarray) -> (default_offsets, sparse_key) for immutable cached
# default structures.
_cached_host_sparse: dict[
    int, tuple[tuple[int, ...], tuple[str, tuple[int, ...]]]
] = {}


@cupy._util.memoize(for_each_device=True)
def _get_cache_init_stream():
    return cupy.cuda.Stream(non_blocking=True)


def _is_stream_capturing():
    runtime = cupy.cuda.runtime
    if runtime.is_hip:
        return False
    stream = cupy.cuda.get_current_stream()
    return (
        stream.ptr not in (0, runtime.streamLegacy) and stream.is_capturing()
    )


def _make_binary_structure_host(rank, connectivity):
    if connectivity < 1:
        connectivity = 1
    if rank < 1:
        return numpy.asarray(True, dtype=bool)
    output = numpy.fabs(numpy.indices([3] * rank) - 1)
    output = numpy.add.reduce(output, 0)
    return numpy.asarray(output <= connectivity, dtype=bool, order='C')


def _permanent_default_binary_structure(rank):
    """Return a permanent, non-evicting connectivity-1 cross structure.

    For ``rank`` 1..4 (120 B/device total), caches one immutable structure per
    device so repeated default morphology calls avoid H2D allocation and
    synchronization (and remain safe for CUDA Graph capture after warmup).
    """
    if rank < 1 or rank > _MAX_PERMANENT_DEFAULT_RANK:
        return cupy.asarray(_make_binary_structure_host(rank, 1))
    device_id = cupy.cuda.runtime.getDevice()
    key = (device_id, rank)
    arr = _permanent_default_structures.get(key)
    if arr is not None:
        return arr
    if _is_stream_capturing():
        raise RuntimeError(
            'Default morphology structure must be warmed up once outside '
            'CUDA Graph capture before capturing.'
        )
    with _permanent_default_lock:
        arr = _permanent_default_structures.get(key)
        if arr is not None:
            return arr
        host = _make_binary_structure_host(rank, 1)
        host.setflags(write=False)
        any_nz = bool(host.any())
        all_nz = bool(host.all()) if any_nz else False
        if rank >= 2:
            _cached_host_sparse[id(host)] = (
                (1,) * rank, ('cross', host.shape))
        with cupy.cuda.Device(device_id):
            stream = _get_cache_init_stream()
            with stream:
                arr = cupy.asarray(host, dtype=bool, order='C')
            stream.synchronize()
        _cached_footprint_host[id(arr)] = (any_nz, all_nz, host)
        _permanent_default_structures[key] = arr
        return arr


def _inspect_footprint(footprint):
    """Inspect a footprint array for any/all-nonzero with minimal syncs.

    Returns ``(any_nonzero, all_nonzero, host_bool)``. For small footprints
    (``size <= _SMALL_FOOTPRINT_SYNC_LIMIT``) a single small D2H copy replaces
    multiple reduction launches and enables host-side kernel specialization.
    """
    if isinstance(footprint, cupy.ndarray):
        cached = _cached_footprint_host.get(id(footprint))
        if cached is not None:
            return cached
        if footprint.size == 0:
            return False, False, numpy.empty(footprint.shape, dtype=bool)
        if footprint.size <= _SMALL_FOOTPRINT_SYNC_LIMIT:
            host = cupy.asnumpy(footprint)
            if host.dtype != bool:
                host = host.astype(bool)
            any_nz = bool(host.any())
            all_nz = bool(host.all()) if any_nz else False
            return any_nz, all_nz, host
        nnz = int(cupy.count_nonzero(footprint))
        return nnz > 0, nnz == footprint.size, None
    host = numpy.asarray(footprint, dtype=bool)
    any_nz = bool(host.any())
    all_nz = bool(host.all()) if any_nz else False
    return any_nz, all_nz, host


def _is_integer_output(output, input):
    if output is None:
        return input.dtype.kind in 'iu'
    elif isinstance(output, cupy.ndarray):
        return output.dtype.kind in 'iu'
    return cupy.dtype(output).kind in 'iu'


def _check_cval(mode, cval, integer_output):
    if mode == 'constant' and integer_output and not cupy.isfinite(cval):
        raise NotImplementedError("Non-finite cval is not supported for "
                                  "outputs with integer dtype.")


def _init_weights_dtype(input):
    """Initialize filter weights based on the input array.

    This helper is only used during initialization of some internal filters
    like prewitt and sobel to avoid costly double-precision computation.
    """
    if input.dtype.kind == "c":
        return cupy.promote_types(input.real.dtype, cupy.complex64)
    return cupy.promote_types(input.real.dtype, cupy.float32)


def _get_weights_dtype(input, weights):
    if weights.dtype.kind == "c" or input.dtype.kind == "c":
        return cupy.promote_types(input.real.dtype, cupy.complex64)
    elif weights.dtype.kind in 'iub':
        # convert integer dtype weights to double as in SciPy
        return cupy.float64
    return cupy.promote_types(input.real.dtype, cupy.float32)


def _get_output(output, input, shape=None, complex_output=False):
    shape = input.shape if shape is None else shape
    if output is None:
        if complex_output:
            _dtype = cupy.promote_types(input.dtype, cupy.complex64)
        else:
            _dtype = input.dtype
        output = cupy.empty(shape, dtype=_dtype)
    elif isinstance(output, (type, cupy.dtype)):
        if complex_output and cupy.dtype(output).kind != 'c':
            warnings.warn("promoting specified output dtype to complex")
            output = cupy.promote_types(output, cupy.complex64)
        output = cupy.empty(shape, dtype=output)
    elif isinstance(output, str):
        output = cupy.dtype(output)
        if complex_output and output.kind != 'c':
            raise RuntimeError("output must have complex dtype")
        output = cupy.empty(shape, dtype=output)
    elif output.shape != shape:
        raise RuntimeError("output shape not correct")
    elif complex_output and output.dtype.kind != 'c':
        raise RuntimeError("output must have complex dtype")
    return output


def _fix_sequence_arg(arg, ndim, name, conv=lambda x: x):
    if isinstance(arg, str):
        return [conv(arg)] * ndim
    try:
        arg = iter(arg)
    except TypeError:
        return [conv(arg)] * ndim
    lst = [conv(x) for x in arg]
    if len(lst) != ndim:
        msg = "{} must have length equal to input rank".format(name)
        raise RuntimeError(msg)
    return lst


def _check_origin(origin, width):
    origin = int(origin)
    if (width // 2 + origin < 0) or (width // 2 + origin >= width):
        raise ValueError('invalid origin')
    return origin


def _check_mode(mode):
    if mode not in ('reflect', 'constant', 'nearest', 'mirror', 'wrap',
                    'grid-mirror', 'grid-wrap', 'grid-reflect'):
        msg = f'boundary mode not supported (actual: {mode})'
        raise RuntimeError(msg)
    return mode


def _check_axes(axes, ndim):
    if axes is None:
        return tuple(range(ndim))
    elif cupy.isscalar(axes):
        axes = (operator.index(axes),)
    elif isinstance(axes, Iterable):
        axes = tuple(operator.index(ax) for ax in axes)
        for ax in axes:
            if ax < -ndim or ax > ndim - 1:
                raise AxisError(f"specified axis: {ax} is out of range")
        axes = tuple(ax % ndim if ax < 0 else ax for ax in axes)
    else:
        message = "axes must be an integer, iterable of integers, or None"
        raise ValueError(message)
    if len(tuple(set(axes))) != len(axes):
        raise ValueError("axes must be unique")
    return axes


def _get_inttype(input):
    # The integer type to use for indices in the input array
    # The indices actually use byte positions and we can't just use
    # input.nbytes since that won't tell us the number of bytes between the
    # first and last elements when the array is non-contiguous
    nbytes = sum((x-1)*abs(stride) for x, stride in
                 zip(input.shape, input.strides)) + input.dtype.itemsize
    return 'int' if nbytes < (1 << 31) else 'ptrdiff_t'


def _expand_origin(ndim_image, axes, origin):
    num_axes = len(axes)
    origins = _fix_sequence_arg(origin, num_axes, 'origin', int)
    if num_axes < ndim_image:
        # set origin = 0 for any axes not being filtered
        origins_temp = [
            0,
        ] * ndim_image
        for o, ax in zip(origins, axes):
            origins_temp[ax] = o
        origins = origins_temp
    return origins


def _expand_footprint(ndim_image, axes, footprint, footprint_name='footprint'):
    num_axes = len(axes)
    if num_axes < ndim_image:
        if footprint.ndim != num_axes:
            raise RuntimeError(
                f'{footprint_name}.ndim ({footprint.ndim}) '
                f'must match len(axes) ({num_axes})'
            )

        footprint = cupy.expand_dims(
            footprint, tuple(ax for ax in range(ndim_image) if ax not in axes)
        )
    return footprint


def _expand_mode(ndim_image, axes, mode):
    num_axes = len(axes)
    if not isinstance(mode, str) and isinstance(mode, Iterable):
        # set mode = 'constant' for any axes not being filtered
        modes = _fix_sequence_arg(mode, num_axes, 'mode', str)
        modes_temp = ['constant'] * ndim_image
        for m, ax in zip(modes, axes):
            modes_temp[ax] = m
        mode = modes_temp
    return mode


def _generate_boundary_condition_ops(mode, ix, xsize, int_t="int",
                                     float_ix=False):
    min_func = "fmin" if float_ix else "min"
    max_func = "fmax" if float_ix else "max"
    if mode in ['reflect', 'grid-mirror']:
        ops = '''
        if ({ix} < 0) {{
            {ix} = - 1 -{ix};
        }}
        {ix} %= {xsize} * 2;
        {ix} = {min}({ix}, 2 * {xsize} - 1 - {ix});'''.format(
            ix=ix, xsize=xsize, min=min_func)
        if not float_ix:
            ops = '''
        if ({ix} < 0 || {ix} >= {xsize}) {{{ops}
        }}'''.format(ix=ix, xsize=xsize, ops=ops)
    elif mode == 'mirror':
        ops = '''
        if ({xsize} == 1) {{
            {ix} = 0;
        }} else {{
            if ({ix} < 0) {{
                {ix} = -{ix};
            }}
            {ix} = 1 + ({ix} - 1) % (({xsize} - 1) * 2);
            {ix} = {min}({ix}, 2 * {xsize} - 2 - {ix});
        }}'''.format(ix=ix, xsize=xsize, min=min_func)
        if not float_ix:
            ops = '''
        if ({ix} < 0 || {ix} >= {xsize}) {{{ops}
        }}'''.format(ix=ix, xsize=xsize, ops=ops)
    elif mode == 'nearest':
        ops = '''
        {ix} = {min}({max}(({T}){ix}, ({T})0), ({T})({xsize} - 1));'''.format(
            ix=ix, xsize=xsize, min=min_func, max=max_func,
            # force using 64-bit signed integer for ptrdiff_t,
            # see cupy/cupy#6048
            T=('int' if int_t == 'int' else 'long long'))
    elif mode == 'grid-wrap':
        ops = '''
        {ix} %= {xsize};
        if ({ix} < 0) {{
            {ix} += {xsize};
        }}'''.format(ix=ix, xsize=xsize)
        if not float_ix:
            ops = '''
        if ({ix} < 0 || {ix} >= {xsize}) {{{ops}
        }}'''.format(ix=ix, xsize=xsize, ops=ops)
    elif mode == 'wrap':
        ops = '''
        if ({ix} < 0) {{
            {ix} += ({sz} - 1) * (({int_t})(-{ix} / ({sz} - 1)) + 1);
        }} else if ({ix} > ({sz} - 1)) {{
            {ix} -= ({sz} - 1) * ({int_t})({ix} / ({sz} - 1));
        }};'''.format(ix=ix, sz=xsize, int_t=int_t)
    elif mode in ['constant', 'grid-constant']:
        ops = '''
        if (({ix} < 0) || {ix} >= {xsize}) {{
            {ix} = -1;
        }}'''.format(ix=ix, xsize=xsize)
    return ops


def _generate_indices_ops(ndim, int_type, offsets):
    code = '{type} ind_{j} = _i % ysize_{j} - {offset}; _i /= ysize_{j};'
    body = [code.format(type=int_type, j=j, offset=offsets[j])
            for j in range(ndim-1, 0, -1)]
    return '{type} _i = i;\n{body}\n{type} ind_0 = _i - {offset};'.format(
        type=int_type, body='\n'.join(body), offset=offsets[0])
