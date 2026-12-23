"""Round the weighted RMSNorm once before BF16 modulation."""

import torch


def reference(x, weight, scale, shift, eps):
    values = x.float()
    inverse = (values.square().mean(-1, keepdim=True) + eps).rsqrt()
    weighted = (values * inverse * weight.float()).bfloat16()
    return weighted * scale.add(1) + shift


def cases(device):
    options = dict(device=device, dtype=torch.bfloat16)
    for label, b, s, d in (
        ("one_row", 1, 1, 2048),
        ("strided", 2, 5, 4096),
        ("broadcast", 2, 8, 4096),
        ("benchmark", 1, 1024, 2048),
    ):
        x = torch.randn(b, s, d, **options)
        weight = torch.randn(d, **options)
        scale, shift = torch.randn(2, b, 1, d, **options).unbind()
        if label == "strided":
            x = x.transpose(0, 1).contiguous().transpose(0, 1)
            weight = torch.randn(d * 2, **options)[::2]
        yield label, (x, weight, scale, shift, 1e-6)


def invalid_cases(device):
    _, (x, weight, scale, shift, eps) = next(cases(device))
    yield (x, weight, scale[:, 0], shift, eps), ValueError
    yield (x[..., :32], weight[:32], scale[..., :32], shift[..., :32], eps), ValueError
