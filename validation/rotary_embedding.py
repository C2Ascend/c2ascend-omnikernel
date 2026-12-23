"""Adjacent-pair RoPE with a shared table per token."""

import torch


def reference(x, cos, sin, interleaved):
    if interleaved is not False:
        raise ValueError("only interleaved=False is supported")
    even, odd = x.float().unflatten(-1, (x.size(-1) // 2, 2)).unbind(-1)
    c = cos.float().unsqueeze(1)
    s = sin.float().unsqueeze(1)
    pairs = torch.stack((c * even - s * odd, s * even + c * odd), -1)
    return pairs.flatten(2).to(x.dtype)


def _inputs(device, tokens, heads, width):
    x = torch.randn(tokens, heads, width, device=device, dtype=torch.bfloat16)
    phase = torch.randn(tokens, width // 2, device=device)
    return x, phase.cos(), phase.sin(), False


def cases(device):
    yield "packed_tail", _inputs(device, 7, 3, 96)
    x, cos, sin, _ = _inputs(device, 9, 4, 128)
    yield "strided", (x[:, ::2], cos.bfloat16(), sin.bfloat16(), False)
    shifted = x.new_ones(x.numel() + 1)[1:].view_as(x)
    yield "odd_offset", (shifted, cos, sin, False)
    yield "benchmark", _inputs(device, 1024, 16, 128)


def invalid_cases(device):
    x, cos, sin, _ = _inputs(device, 4, 2, 64)
    yield (x[..., :-1], cos, sin, False), ValueError
    yield (x, cos[:, :-1], sin, False), ValueError
    yield (x, cos, sin, True), ValueError
