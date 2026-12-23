"""Independent channel-wise normalization for WAN VAE tensors."""

import math

import torch
import torch.nn.functional as F

CHECK_STRIDE = True


def reference(x, gamma, bias, rms_scale, eps):
    normalized = F.normalize(x.float(), p=2, dim=1, eps=eps)
    factor = math.sqrt(x.size(1)) if rms_scale is None else rms_scale
    affine = normalized * factor * gamma.float()[:, None, None, None]
    if bias is not None:
        affine = affine + bias.float()[:, None, None, None]
    dtype = torch.promote_types(x.dtype, gamma.dtype)
    result = F.silu(affine).to(dtype)
    if result.stride() == x.stride():
        return result
    return torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=dtype).copy_(result)


def cases(device):
    def make(channels, shape, dtype):
        data = torch.randn((*shape, channels), device=device, dtype=dtype)
        weight = torch.randn(channels, device=device, dtype=dtype)
        return data.movedim(-1, 1), weight

    x, w = make(7, (2, 3, 4, 5), torch.bfloat16)
    yield "irregular_channels", (x, w, None, None, 1e-6)
    yield "mixed_precision", (x, w.float(), w, 2.0, 1e-6)
    yield "zero_norm", (torch.zeros_like(x), w, w.float(), 1.0, 1e-6)
    x, w = make(1024, (1, 1, 2, 3), torch.float16)
    yield "channel_limit", (x, w, w, None, 1e-6)
    x, w = make(128, (1, 8, 32, 48), torch.bfloat16)
    yield "benchmark", (x, w, None, None, 1e-6)


def invalid_cases(device):
    x = torch.zeros((1, 2, 3, 4, 5), device=device)
    w = torch.ones(2, device=device)
    yield (x, w, None, None, 1e-6), ValueError
    x = x.movedim(1, -1).contiguous().movedim(-1, 1)
    yield (x, w[:1], w, None, 1e-6), ValueError
    yield (x, w, w, None, 0.0), ValueError
