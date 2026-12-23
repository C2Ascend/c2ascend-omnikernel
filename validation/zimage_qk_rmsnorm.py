"""Per-head RMS normalization on contiguous tensors and fused QKV slices."""

import torch


MEMORY_FORMAT = torch.contiguous_format
DEMO_CASES = ("strided", "contiguous")
COMPARE_CONTIGUOUS = True


def reference(x, weight, eps):
    values = x.float()
    inverse = (values.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (values * inverse).bfloat16() * weight


def _slice(device, tokens, heads):
    packed = torch.randn(1, tokens, 3, heads, 128, dtype=torch.bfloat16, device=device)
    return packed[:, :, 0]


def cases(device):
    weight = torch.randn(128, device=device, dtype=torch.bfloat16)
    x = _slice(device, 257, 8)
    yield "strided", (x, weight, 1e-6)
    yield "contiguous", (x.contiguous(), weight, 1e-6)
    yield "zero_head", (x.new_zeros((1, 1, 1, 128)), weight, 1e-5)
    yield "empty_sequence", (x[:, :0], weight, 1e-6)
    yield "benchmark", (_slice(device, 1024, 16), weight, 1e-6)


def invalid_cases(device):
    x = _slice(device, 3, 2)
    weight = x.new_ones(128)
    yield (x[..., :64], weight[:64], 1e-6), None
    yield (x, x.new_ones(256)[::2], 1e-6), None
    yield (x, weight[:-1], 1e-6), ValueError
