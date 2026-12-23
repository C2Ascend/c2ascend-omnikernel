"""Dense convolution input built by concatenation and zero padding."""

import torch
import torch.nn.functional as F

EXACT = True
MEMORY_FORMAT = torch.contiguous_format


def reference(x, cache_x, padding):
    spatial = tuple(padding[:4])
    front = padding[4] - cache_x.size(2)
    merged = torch.cat((cache_x, x), dim=2)
    return F.pad(merged, (*spatial, front, 0)).contiguous()


def cases(device):
    x = torch.randn(1, 3, 4, 5, 7, device=device)
    yield "cache_only_front", (x, x[:, :, :2], (0, 0, 0, 0, 2, 0))
    yield "strided", (x[..., ::2], x[:, :, :1, :, ::2], (1, 1, 2, 2, 3, 0))
    yield "empty_cache", (x, x[:, :, :0], (1, 1, 1, 1, 1, 0))
    wide = torch.randn(1, 2, 3, 83, 99, device=device)
    yield "spatial_tiles", (wide, wide[:, :, :1].contiguous(), (1, 1, 1, 1, 2, 0))
    x = torch.randn(1, 64, 8, 32, 48, device=device, dtype=torch.bfloat16)
    yield "benchmark", (x, x[:, :, -2:].contiguous(), (1, 1, 1, 1, 2, 0))
    x = torch.randn(2, 3, 3, 8, 9, device=device, dtype=torch.float16)
    cache = x[:, :, :1].float()
    yield "mixed_dtype", (x, cache, (2, 2, 1, 1, 2, 0))
    yield "cache_only", (x[:, :, :0], cache, (1, 1, 1, 1, 2, 0))
    yield "zero_width", (x[..., :0], cache[..., :0], (1, 1, 1, 1, 2, 0))


def invalid_cases(device):
    x = torch.zeros((1, 3, 2, 3, 4), device=device)
    yield (x, x, (1, 1, 1, 1, 1, 0)), ValueError
    yield (x, x, (2, 1, 1, 1, 2, 0)), ValueError
    yield (x, x[:, :1], (1, 1, 1, 1, 2, 0)), ValueError
