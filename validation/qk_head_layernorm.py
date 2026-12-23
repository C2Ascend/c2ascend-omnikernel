"""Head-wise, affine-free LayerNorm of Q and K tensors."""

import torch
from torch.nn import functional as F


MEMORY_FORMAT = torch.contiguous_format


def reference(q, k, eps):
    return tuple(F.layer_norm(t.float(), (t.size(-1),), eps=eps).to(t.dtype) for t in (q, k))


def _inputs(device, tokens, heads, width):
    q, k = torch.randn(2, 1, tokens, heads, width, device=device, dtype=torch.bfloat16).unbind(0)
    return q, k, 1e-6


def cases(device):
    yield "tail", _inputs(device, 7, 3, 80)
    q, k, eps = _inputs(device, 5, 4, 128)
    yield "strided", (q[:, ::2], k[:, :3], eps)
    yield "zero_variance", (torch.ones_like(q), torch.zeros_like(k), 1e-5)
    yield "empty", (q[:, :0], k[:, :0], eps)
    yield "benchmark", _inputs(device, 1024, 8, 128)


def invalid_cases(device):
    q, k, eps = _inputs(device, 4, 2, 64)
    yield (q, k[:, :1], eps), ValueError
    yield (q, k.float(), eps), ValueError
