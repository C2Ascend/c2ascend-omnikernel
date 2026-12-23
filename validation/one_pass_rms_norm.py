"""Last-axis RMS normalization with FP32 weights and reduction."""

import torch


def reference(x, w, eps):
    values = x.float()
    inverse = (values.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (values * inverse * w.float()).to(x.dtype)


def cases(device):
    for label, shape, dtype in (
        ("zero", (1, 64), torch.float32),
        ("wide", (2, 4608), torch.bfloat16),
        ("strided_tail", (2, 17, 193), torch.float16),
        ("benchmark", (1, 1024, 2048), torch.bfloat16),
    ):
        x = torch.randn(shape, device=device, dtype=dtype)
        if label == "zero":
            x.zero_()
        if label == "strided_tail":
            x = x.transpose(0, 1)
        w = torch.randn(shape[-1], device=device, dtype=dtype)
        yield label, (x, w, 1e-6)


def invalid_cases(device):
    _, (x, w, eps) = next(cases(device))
    yield (x, w[:-1], eps), ValueError
    yield (x[..., :0], w[:0], eps), ValueError
