"""Store pre-quantized DSA index keys and their scales in packed pages."""

import torch

from ..utils.registry import get_impl_by_name, register_impl, register_operator

OP = "mem_cache.store_index_k_with_scale"
_SCALE_DTYPE = {torch.int8: torch.float16, torch.float8_e4m3fn: torch.float32}

_triton_fn = None
_torch_native_fn = None


@register_impl(OP, "auto")
@register_impl(OP, "triton")
def _triton_impl(*args):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.mem_cache.store_index_k_with_scale import (
            store_index_k_with_scale,
        )

        _triton_fn = store_index_k_with_scale
    return _triton_fn(*args)


@register_impl(OP, "torch_native")
def _torch_native_impl(*args):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.mem_cache.store_index_k_with_scale import (
            store_index_k_with_scale,
        )

        _torch_native_fn = store_index_k_with_scale
    return _torch_native_fn(*args)


@register_operator(OP)
def store_index_k_with_scale(
    cache: torch.Tensor,
    loc: torch.Tensor,
    index_k: torch.Tensor,
    index_k_scale: torch.Tensor,
    page_size: int,
    *,
    impl: str = "auto",
) -> None:
    """Write pre-quantized keys and scales in place. Auto selects Triton.

    All tensors must be contiguous. Each uint8 cache row holds page_size keys
    followed by their scales. Callers must align the cache start address to
    2 bytes for FP16 scales or 4 bytes for FP32 scales. Slot IDs may be in any order.
    Callers must provide N unique int32/int64 slots in [0, cache.shape[0] * page_size).
    Keys are [N,128] or [N,1,128], scales are [N] or [N,1].
    Supported pairs are INT8/FP16 and FP8 E4M3FN/FP32.
    """
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if loc.ndim != 1 or loc.dtype not in (torch.int32, torch.int64):
        raise ValueError("loc must be a 1D int32 or int64 tensor")
    n = loc.numel()
    if index_k.shape not in ((n, 128), (n, 1, 128)):
        raise ValueError("index_k must have N rows of 128 elements")
    if index_k_scale.shape not in ((n,), (n, 1)):
        raise ValueError("index_k_scale must have one scale per slot")
    if _SCALE_DTYPE.get(index_k.dtype) != index_k_scale.dtype:
        raise ValueError("Expected INT8/FP16 or FP8 E4M3FN/FP32 keys and scales")
    page_bytes = page_size * (128 + index_k_scale.element_size())
    if cache.dtype != torch.uint8 or cache.ndim != 2 or cache.shape[1] != page_bytes:
        raise ValueError(f"cache must have uint8 pages of {page_bytes} bytes")
    if not (
        cache.is_contiguous()
        and loc.is_contiguous()
        and index_k.is_contiguous()
        and index_k_scale.is_contiguous()
    ):
        raise ValueError("All tensors must be contiguous")
    if not (cache.device == loc.device == index_k.device == index_k_scale.device):
        raise ValueError("All tensors must share a device")
    fn = get_impl_by_name(OP, impl)
    if n and cache.shape[0]:
        fn(cache, loc, index_k, index_k_scale, page_size)
