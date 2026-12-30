"""Opt-in padding for CUDA object gathers on the asynchronous transport.

Keep the serialized length on the tensor itself through resize_(). The only
address-based action is a FIFO memset submitted just before the collective.
No global address registry and no role cleanup on Python scope exit.
"""

import os


def install_object_hints():
    """Call once before using distributed object collectives."""
    if os.getenv("METAOPS_NCCL_TRANSPORT") != "async_tcp":
        return
    import ctypes as c
    from functools import wraps

    import torch
    import torch.distributed.distributed_c10d as c10d

    if getattr(c10d.all_gather, "_metaops_padding", False):
        return
    serialize = c10d._object_to_tensor
    gather = c10d.all_gather
    clear = c.CDLL(None).cudaMemsetAsync
    clear.argtypes = [c.c_void_p, c.c_int, c.c_size_t, c.c_void_p]

    @wraps(serialize)
    def sized(*args, **kwargs):
        tensor, size = serialize(*args, **kwargs)
        if tensor.is_cuda and tensor.dtype == torch.uint8 and tensor.is_contiguous():
            tensor._metaops_serialized_bytes = tensor.numel()
        return tensor, size

    @wraps(gather)
    def padded(tensor_list, tensor, *args, **kwargs):
        length = getattr(tensor, "_metaops_serialized_bytes", None)
        if length is not None:
            del tensor._metaops_serialized_bytes
            if tensor.is_cuda and tensor.dtype == torch.uint8 and tensor.is_contiguous():
                extra = tensor.numel() - length
                stream = torch.cuda.current_stream(tensor.device).cuda_stream
                if extra > 0 and clear(tensor.data_ptr() + length, 0, extra, stream):
                    raise RuntimeError("cannot enqueue object padding")
        return gather(tensor_list, tensor, *args, **kwargs)

    padded._metaops_padding = True
    c10d._object_to_tensor = sized
    c10d.all_gather = padded
