"""LayerNorm followed by per-sample FP32 modulation."""

import torch
from torch.nn import functional as F


def reference(x, scale, shift, eps):
    norm = F.layer_norm(x.float(), x.shape[-1:], eps=eps)
    gain = scale.float().add(1)[:, None, :]
    return (norm * gain + shift.float()[:, None, :]).to(x.dtype)


def cases(device):
    options = dict(dtype=torch.bfloat16, device=device)
    for label, b, s, d in (
        ("constant", 1, 1, 64),
        ("tail", 2, 7, 191),
        ("strided", 2, 5, 2240),
        ("benchmark", 1, 1024, 2240),
    ):
        x = torch.randn(b, s, d, **options)
        if label == "constant":
            x.fill_(2)
        if label == "strided":
            x = x.transpose(0, 1).contiguous().transpose(0, 1)
        yield label, (x, torch.randn(b, d, **options), torch.randn(b, d, **options), 1e-5)


def invalid_cases(device):
    _, (x, scale, shift, eps) = next(cases(device))
    yield (x, scale[:, :-1], shift, eps), ValueError
    yield (x, scale, shift, -eps), ValueError
