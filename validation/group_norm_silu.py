"""GroupNorm and SiLU in a separate FP32 eager path."""

import torch
import torch.nn.functional as F

MEMORY_FORMAT = torch.contiguous_format


def reference(x, weight, bias, num_groups, eps):
    normalized = F.group_norm(
        x.float(), num_groups, weight=weight.float(), bias=bias.float(), eps=eps
    )
    return F.silu(normalized).to(dtype=x.dtype).contiguous()


def cases(device):
    def make(shape, groups, dtype):
        x = torch.randn(shape, device=device, dtype=dtype)
        params = torch.randn(2, shape[1], device=device, dtype=dtype)
        return x, params[0], params[1], groups, 1e-5

    yield "minimal", make((1, 2, 1), 1, torch.float32)
    x, *rest = make((2, 12, 7, 13), 4, torch.float16)
    yield "strided", (x.transpose(2, 3), *rest)
    x, *rest = make((1, 8, 3, 5, 7), 2, torch.bfloat16)
    yield "constant", (torch.ones_like(x), *rest)
    yield "benchmark", make((2, 128, 32, 32), 32, torch.bfloat16)


def invalid_cases(device):
    x = torch.ones((1, 4, 2, 2), device=device)
    w = torch.ones(4, device=device)
    yield (x, w, w, 3, 1e-5), ValueError
    yield (x[:, :, :1, :1], w, w, 4, 1e-5), ValueError
    yield (x, w[:-1], w, 1, 1e-5), ValueError
