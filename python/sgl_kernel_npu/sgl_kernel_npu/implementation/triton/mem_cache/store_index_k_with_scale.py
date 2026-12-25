"""A single Triton-Ascend launch stores both fields of each DSA index slot."""

import torch
import triton
import triton.language as tl

from ...utils.device_utils import get_npu_core_counts


@triton.jit
def _store_index_row(
    cache,
    loc,
    keys,
    scales,
    row,
    PAGE_SIZE: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    row = tl.cast(row, tl.int64)
    slot = tl.load(loc + row).to(tl.int64)
    page = slot // PAGE_SIZE
    # Keys skip prior scale regions. Scales also skip this page's keys.
    key_offset = slot * 128 + page * (PAGE_SIZE * SCALE_BYTES)
    scale_offset = slot * SCALE_BYTES + (page + 1) * (PAGE_SIZE * 128)

    k = tl.arange(0, 128)
    key = tl.load(keys + row * 128 + k)
    tl.store(cache + key_offset + k, key)
    scale = tl.load(scales + row)
    tl.store((cache + scale_offset).to(scales.dtype), scale)


@triton.jit
def _store_index_k_with_scale_kernel(
    cache,
    loc,
    keys,
    scales,
    num_rows,
    PAGE_SIZE: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
):
    pid = tl.program_id(0)
    # Keep input reads contiguous even when loc scatters writes across pages.
    rows_per_core = tl.cdiv(num_rows, tl.num_programs(0))
    start = pid * rows_per_core
    end = tl.minimum(start + rows_per_core, num_rows)
    for row in range(start, end):
        _store_index_row(cache, loc, keys, scales, row, PAGE_SIZE, SCALE_BYTES)


def store_index_k_with_scale(cache, loc, index_k, index_k_scale, page_size):
    num_rows = loc.numel()
    _, vector_cores = get_npu_core_counts(loc.device.index)
    _store_index_k_with_scale_kernel[(min(num_rows, vector_cores),)](
        cache,
        loc,
        index_k.view(torch.uint8),
        index_k_scale,
        num_rows,
        PAGE_SIZE=page_size,
        SCALE_BYTES=index_k_scale.element_size(),
    )
