"""Prepare a WAN VAE chunk and optional next-chunk state."""

import torch
import torch.nn.functional as F

EXACT = True
MEMORY_FORMAT = torch.channels_last_3d


def _empty_channels_last(shape, device, dtype=None):
    _, c, t, h, w = shape
    strides = (t * h * w * c, 1, h * w * c, w * c, c)
    return torch.empty_strided(shape, strides, device=device, dtype=dtype)


def _channels_last(x):
    if x.is_contiguous(memory_format=MEMORY_FORMAT):
        return x
    # Ordinary contiguous() treats empty tensors as contiguous regardless of stride.
    if not x.numel():
        return _empty_channels_last(x.shape, x.device, x.dtype)
    return x.movedim(1, -1).contiguous().movedim(-1, 1)


def reference(x, cache_x, padding, keep_cache_t):
    left, right, top, bottom, front, back = padding
    if left != right or top != bottom or back != 0:
        return None
    if cache_x is not None:
        front = max(0, front - cache_x.size(2))
        x = torch.cat((cache_x, x), dim=2)
    padded = F.pad(x, (left, right, top, bottom, front, 0))
    result = _channels_last(padded)
    if keep_cache_t <= 0:
        return result
    state = result[:, :, -keep_cache_t:, top : top + x.size(3), left : left + x.size(4)]
    return result, _channels_last(state)


def cases(device):
    x = torch.randn(2, 5, 3, 4, 7, device=device)
    yield "no_cache", (x, None, (1, 1, 2, 2, 1, 0), 0)
    yield "long_cache", (x, x[:, :, :2], (1, 1, 0, 0, 1, 0), 9)
    x = _channels_last(x)
    yield "keep_zeros", (x, None, (0, 0, 1, 1, 2, 0), 5)
    empty = _empty_channels_last((1, 4, 2, 3, 0), device)
    yield "empty_width", (empty, None, (1, 1, 1, 1, 0, 0), 1)
    block = _channels_last(x[:, :, :1])
    yield "keep_previous", (x, block, (1, 1, 1, 1, 2, 0), 4)
    x = torch.randn(1, 64, 8, 32, 48, device=device, dtype=torch.bfloat16)
    x = _channels_last(x)
    yield "benchmark", (x, x[:, :, :2].clone(), (1, 1, 1, 1, 2, 0), 2)


def invalid_cases(device):
    x = torch.zeros((1, 4, 3, 5, 5), device=device)
    yield (x, None, (1, 2, 1, 1, 2, 0), 0), None
    yield (x, None, (1, 1, 1, 1, 2, 1), 1), None
    yield (x, x[..., :3], (1, 1, 1, 1, 2, 0), 0), ValueError
