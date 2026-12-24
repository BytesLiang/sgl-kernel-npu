# store_index_k_with_scale

## Hardware support

| Implementation | arch22 | arch35 |
| --- | --- | --- |
| `triton` | Unverified | Unverified |
| `torch_native` | Unverified | Unverified |

## Signature

```python
from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

store_index_k_with_scale(cache, loc, index_k, index_k_scale, page_size, *, impl="auto")
```

## Description

Write already quantized DSA index keys and scales into a paged cache. Each page contains all S keys followed by all S scales. The operator preserves the encoded bytes of both fields.

For slot `s`, let `p, i = divmod(s, S)`. Within page `p` the key starts at byte `128 * i` and the scale at byte `128 * S + B * i`, where B is the scale size in bytes. Empty updates and zero-page caches are no-ops.

## Parameters and return value

All tensors must be contiguous and on the same NPU. Slot IDs in `loc` may be in any order. Callers must ensure all destinations are unique per call and within `[0, P * S)`. The Triton kernel writes directly to each slot, so invalid IDs can cause out-of-bounds writes. Inputs must not alias the destination.

| Parameter | Type and shape | Meaning and constraints |
| --- | --- | --- |
| `cache` | uint8 [P, S × (128 + B)] | Writable pages packed without gaps. Callers must ensure the first byte is aligned to B bytes (2 for FP16 scales, 4 for FP32), including for sliced views. |
| `loc` | int32 or int64 [N] | Global index slots or already compressed KPool write slots. |
| `index_k` | INT8 or FP8 E4M3FN [N, 128] or [N, 1, 128] | One 128-byte key per slot. |
| `index_k_scale` | [N] or [N, 1] | FP16 for INT8 (B = 2), FP32 for FP8 (B = 4). |
| `page_size` | int | Positive number S of physical index slots per page. |
| `impl` | str | Keyword-only. Default `"auto"` selects `"triton"`. Use `"torch_native"` for comparison. |

| Return value | Meaning |
| --- | --- |
| None | Updates only the selected slots in place. |

## triton backend

One kernel computes byte offsets and stores both fields. The scale region can occupy a fraction of a key row.

## torch_native backend

The reference uses indexed assignment into separate views of the key and scale regions.

## Example

```python
import torch
from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

size = 32
cache = torch.zeros((2, size * 130), dtype=torch.uint8, device="npu")
loc = torch.tensor([31, 32], dtype=torch.int64, device="npu")
keys = torch.ones((2, 128), dtype=torch.int8, device="npu")
scales = torch.tensor([0.5, 0.25], dtype=torch.float16, device="npu")
store_index_k_with_scale(cache, loc, keys, scales, size, impl="triton")
assert cache[1, 0].item() == 1
assert cache[1, size * 128:].view(torch.float16)[0].item() == 0.25
```
