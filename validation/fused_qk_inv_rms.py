"""Per-token Q and K inverse RMS, reduced across all heads."""

import torch


TOLERANCES = {torch.float32: (1e-3, 1e-3)}


def reference(qkv, eps):
    def inverse_rms(values):
        squared = values.float().square()
        return (squared.mean(dim=(-1, -2)) + eps).rsqrt()

    q, k, _ = qkv.unbind(2)
    return inverse_rms(q), inverse_rms(k)


def _inputs(device, batch, tokens, heads, width):
    return torch.randn(batch, tokens, 3, heads, width, device=device, dtype=torch.bfloat16)


def cases(device):
    yield "tail", (_inputs(device, 2, 7, 3, 80), 1e-6)
    x = _inputs(device, 1, 4, 4, 64)
    x[:, :, 0].zero_()
    x[:, :, 2].fill_(100)
    yield "zero_q", (x, 1e-5)
    yield "empty", (x[:, :0], 1e-6)
    yield "benchmark", (_inputs(device, 1, 4096, 8, 128), 1e-6)


def invalid_cases(device):
    x = _inputs(device, 1, 4, 2, 32)
    yield (x[:, :, :2].contiguous(), 1e-6), ValueError
    yield (x[:, ::2], 1e-6), ValueError
