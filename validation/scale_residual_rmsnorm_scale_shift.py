"""Preserve the BF16 residual stream returned alongside the modulated tensor."""

import torch

from validation.rmsnorm_scale_shift import reference as modulate


def reference(residual, update, gate, weight, scale, shift, eps):
    merged = residual + update * gate
    return modulate(merged, weight, scale, shift, eps), merged


def cases(device):
    options = dict(device=device, dtype=torch.bfloat16)
    for label, b, s, d in (
        ("zero_gate", 1, 1, 2048),
        ("strided_tail", 2, 7, 4096),
        ("broadcast", 2, 13, 2048),
        ("benchmark", 1, 1024, 2048),
    ):
        residual, update = torch.randn(2, b, s, d, **options).unbind()
        gate, scale, shift = torch.randn(3, b, 1, d, **options).unbind()
        weight = torch.randn(d, **options)
        if label == "zero_gate":
            gate.zero_()
        if label == "strided_tail":
            update = update.transpose(0, 1).contiguous().transpose(0, 1)
        yield label, (residual, update, gate, weight, scale, shift, 1e-6)


def invalid_cases(device):
    _, (residual, update, gate, weight, scale, shift, eps) = next(cases(device))
    yield (residual, update, gate[:, 0], weight, scale, shift, eps), ValueError
    yield (residual, update[:, :, :-1], gate, weight, scale, shift, eps), ValueError
