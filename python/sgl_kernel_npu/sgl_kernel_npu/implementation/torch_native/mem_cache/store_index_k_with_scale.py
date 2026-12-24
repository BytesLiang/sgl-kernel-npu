"""Independent reference using indexed assignment into the two page regions."""

import torch


def store_index_k_with_scale(cache, loc, index_k, index_k_scale, page_size):
    slots = loc.long()
    page, offset = slots // page_size, slots % page_size
    split = page_size * 128
    keys = cache[:, :split].view(cache.shape[0], page_size, 128)
    scales = cache[:, split:].view(cache.shape[0], page_size, -1)
    keys[page, offset] = index_k.view(torch.uint8).reshape(-1, 128)
    scales[page, offset] = index_k_scale.reshape(-1, 1).view(torch.uint8)
