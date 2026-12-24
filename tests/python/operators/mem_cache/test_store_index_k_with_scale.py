import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

# (rows, physical slots per page)
perf_shape = [(1, 128), (32, 128), (2048, 128)]


def generate_data(shape, dtype, loc_dtype):
    n, size = shape
    scale_dtype = torch.float16 if dtype == torch.int8 else torch.float32
    width = size * (128 + scale_dtype.itemsize)
    pages = max(3, n if n <= 32 else (n + size - 1) // size)
    storage = torch.full((pages, width), 0xA5, dtype=torch.uint8)
    # Decode writes one key per request. Prefill spans consecutive pages.
    loc = torch.arange(n, dtype=loc_dtype)
    if n <= 32:
        loc = loc * size + size - 1
    raw = torch.arange(n * 128, dtype=torch.int32).reshape(n, 128)
    keys = (raw + raw[:, :1] // 128).to(torch.uint8).view(dtype)
    scales = torch.arange(n, dtype=torch.int32).to(scale_dtype) + 0.5
    return dict(
        cache=storage, loc=loc, index_k=keys, index_k_scale=scales, page_size=size
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 128), id="dsa-decode-b1"),
        pytest.param((32, 128), id="dsa-decode-b32"),
        pytest.param((2048, 128), id="dsa-prefill"),
        pytest.param((67, 32), id="kpool-short-page"),
        pytest.param((37, 17), id="odd-page-tail"),
        pytest.param((0, 128), id="empty"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_store_index_k_with_scale(shape, dtype, loc_dtype):
    from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if dtype == torch.float8_e4m3fn and get_hardware().generation != Generation.ARCH35:
        pytest.skip("FP8 index cache requires arch35")
    kwargs = generate_data(shape, dtype, loc_dtype)
    executor = check_accuracy(
        store_index_k_with_scale, kwargs=kwargs, mutable_kwargs=("cache",)
    )
    check_performance(
        executor, enable_perf=shape in perf_shape and loc_dtype == torch.int64
    )


def test_discrete_and_boundary_slots():
    from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

    kwargs = generate_data((8, 32), torch.int8, torch.int64)
    kwargs["loc"] = torch.tensor([32, 31, 127, 0, 255, 128, 64, 65], dtype=torch.int64)
    kwargs["index_k"] = kwargs["index_k"][:, None, :]
    kwargs["index_k_scale"] = kwargs["index_k_scale"][:, None]
    check_accuracy(store_index_k_with_scale, kwargs=kwargs, mutable_kwargs=("cache",))


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_multi_row_scale_bits(dtype):
    from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    if dtype == torch.float8_e4m3fn and get_hardware().generation != Generation.ARCH35:
        pytest.skip("FP8 index cache requires arch35")
    kwargs = generate_data((257, 17), dtype, torch.int64)
    kwargs["loc"] = kwargs["loc"].flip(0)
    cache = kwargs["cache"]
    scales = kwargs["index_k_scale"]
    byte_offset = scales.element_size()
    storage = cache.new_full((byte_offset + cache.numel() + 1,), 0xA5)
    kwargs["cache"] = storage[byte_offset:-1].view_as(cache)
    # Preserve the raw encodings of negative zero, a subnormal and a NaN payload.
    if dtype == torch.int8:
        bits = torch.tensor([-32768, 1, 0x7D01], dtype=torch.int16)
    else:
        bits = torch.tensor([-2147483648, 1, 0x7F800123], dtype=torch.int32)
    scales.view(bits.dtype)[:3] = bits
    check_accuracy(store_index_k_with_scale, kwargs=kwargs, mutable_kwargs=("cache",))
    assert (storage[:byte_offset] == 0xA5).all()
    assert storage[-1].item() == 0xA5


@pytest.mark.parametrize("name", ["cache", "loc", "index_k", "index_k_scale"])
def test_reject_noncontiguous_tensor(name):
    from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

    kwargs = generate_data((4, 32), torch.int8, torch.int64)
    x = kwargs[name]
    kwargs[name] = torch.stack((x, x), dim=1)[:, 0]
    assert not kwargs[name].is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        store_index_k_with_scale(**kwargs)
    assert (kwargs["cache"] == 0xA5).all()


def test_zero_page_cache():
    from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

    kwargs = generate_data((2, 32), torch.int8, torch.int32)
    storage = kwargs["cache"]
    kwargs["cache"] = storage[:0]
    check_accuracy(store_index_k_with_scale, kwargs=kwargs, mutable_kwargs=("cache",))
    assert (storage == 0xA5).all()


@pytest.mark.extra_checks
@pytest.mark.parametrize(
    "bad_input,match",
    [
        ("loc", "1D int32 or int64"),
        ("index_k", "128 elements"),
        ("index_k_scale", "INT8/FP16"),
        ("count", "one scale"),
        ("cache", "pages"),
        ("overlap", "contiguous"),
        ("page_size", "positive integer"),
    ],
)
def test_reject_invalid_layout_before_write(bad_input, match):
    from sgl_kernel_npu.operators.mem_cache import store_index_k_with_scale

    kwargs = generate_data((4, 32), torch.int8, torch.int64)
    storage = kwargs["cache"]
    if bad_input == "loc":
        kwargs["loc"] = kwargs["loc"].float()
    elif bad_input == "index_k":
        kwargs["index_k"] = kwargs["index_k"][:, :-1]
    elif bad_input == "index_k_scale":
        kwargs["index_k_scale"] = kwargs["index_k_scale"].float()
    elif bad_input == "count":
        kwargs["index_k_scale"] = kwargs["index_k_scale"][:-1]
    elif bad_input == "cache":
        kwargs["cache"] = storage[:, :-1]
    elif bad_input == "overlap":
        kwargs["cache"] = storage[:1].expand_as(storage)
    else:
        kwargs["page_size"] = 0
    with pytest.raises(ValueError, match=match):
        store_index_k_with_scale(**kwargs)
    assert (storage == 0xA5).all()
