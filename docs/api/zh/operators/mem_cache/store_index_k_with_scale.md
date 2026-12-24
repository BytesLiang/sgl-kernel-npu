# store_index_k_with_scale

## 芯片支持

| 实现 | arch22 | arch35 |
| --- | --- | --- |
| `triton` | 未验证 | 未验证 |
| `torch_native` | 未验证 | 未验证 |

## 函数原型

```python
from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

store_index_k_with_scale(cache, loc, index_k, index_k_scale, page_size, *, impl="auto")
```

## 功能说明

将已量化的 DSA 索引 Key 和 Scale 写入分页缓存。每页先存放 S 个 Key，再存放 S 个 Scale。两个字段均按原始字节写入。

对于槽位 `s`，令 `p, i = divmod(s, S)`。在第 `p` 页内，Key 起始字节为 `128 * i`，Scale 起始字节为 `128 * S + B * i`，其中 B 为单个 Scale 的字节数。写入数量或缓存页数为零时直接返回。

## 参数和返回值

所有张量必须连续且位于同一张 NPU 卡上。`loc` 中的槽位编号可以离散、乱序。调用方必须保证每次写入的槽位互不重复且均在 `[0, P * S)` 范围内。Triton 内核直接按槽位写入，越界编号可能导致越界写入。输入不能与目标缓存共享重叠的内存区域。

| 参数 | 类型和形状 | 含义和约束 |
| --- | --- | --- |
| `cache` | uint8 [P, S × (128 + B)] | 可写缓存，页与页之间无间隔。调用方须保证首地址按 B 字节对齐（FP16 Scale 为 2 字节，FP32 Scale 为 4 字节），切片视图也须满足此要求。 |
| `loc` | int32 或 int64 [N] | 全局索引槽位或 KPool 已压缩的写入槽位。 |
| `index_k` | INT8 或 FP8 E4M3FN [N, 128] 或 [N, 1, 128] | 每个槽位对应一个 128 字节的 Key。 |
| `index_k_scale` | [N] 或 [N, 1] | INT8 对应 FP16（B = 2），FP8 对应 FP32（B = 4）。 |
| `page_size` | int | 每个物理索引页的槽位数 S，必须为正整数。 |
| `impl` | str | 仅限关键字传参。默认 `"auto"` 选择 `"triton"`，可用 `"torch_native"` 对照验证。 |

| 返回值 | 含义 |
| --- | --- |
| None | 原地更新指定槽位，保留其他字节。 |

## triton 后端

在一个内核中计算字节偏移并写入两个字段，支持 Scale 区域不足一整行 Key 的短页。

## torch_native 后端

参考实现分别对 Key 和 Scale 区域建立视图，使用索引赋值完成写入。

## 示例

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
