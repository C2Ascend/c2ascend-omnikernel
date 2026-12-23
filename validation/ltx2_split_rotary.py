"""LTX-2 split-half rotary embedding with per-head tables."""

import torch


MEMORY_FORMAT = torch.contiguous_format


def reference(x, cos, sin):
    heads, width = cos.size(1), cos.size(-1)
    left, right = x.unflatten(-1, (heads, 2, width)).float().unbind(-2)
    c = cos.transpose(1, 2).float()
    s = sin.transpose(1, 2).float()
    first = (left * c).bfloat16().float() - right * s
    second = (right * c).bfloat16().float() + left * s
    return torch.cat((first, second), dim=-1).flatten(2).bfloat16()


def _inputs(device, batch, tokens, heads, width):
    x = torch.randn(batch, tokens, heads * 2 * width, dtype=torch.bfloat16, device=device)
    phase = torch.randn(batch, heads, tokens, width, device=device)
    return x, phase.cos(), phase.sin()


def cases(device):
    yield "tail", _inputs(device, 2, 33, 8, 64)
    x, cos, sin = _inputs(device, 1, 1, 1, 16)
    yield "quarter_turn", (x, torch.zeros_like(cos), torch.ones_like(sin))
    x, cos, sin = _inputs(device, 1, 10, 3, 48)
    yield "strided", (x[:, ::2], cos.bfloat16()[:, :, ::2], sin.bfloat16()[:, :, ::2])
    yield "empty_sequence", (x[:, :0], cos[:, :, :0], sin[:, :, :0])
    yield "benchmark", _inputs(device, 1, 1024, 16, 64)
    x, cos, sin = _inputs(device, 2, 15, 5, 37)
    yield "odd_half_fp16", (x, cos.half(), sin.half())
    yield "split_columns", _inputs(device, 1, 7, 3, 258)
    yield "scalar_half", _inputs(device, 1, 2, 1, 1)
    if torch.device(device).type == "npu":
        yield "long_sequence", _inputs(device, 1, 4096, 32, 64)


def invalid_cases(device):
    x, cos, sin = _inputs(device, 1, 3, 2, 16)
    yield (x[..., :-2], cos, sin), ValueError
    yield (x, cos, sin[:, :, :1]), ValueError
