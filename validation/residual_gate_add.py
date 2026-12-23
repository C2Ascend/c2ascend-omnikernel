"""Gated residual update with input-precision intermediate storage."""

import torch


def reference(residual, update, gate):
    product = torch.mul(gate.float(), update.float()).to(update.dtype)
    return torch.add(residual.float(), product.float()).to(residual.dtype)


def _inputs(device, shape, dtype, broadcast):
    gate_shape = (1,) * (len(shape) - 1) + shape[-1:] if broadcast else shape
    return tuple(
        torch.randn(size, device=device, dtype=dtype) for size in (shape, shape, gate_shape)
    )


def cases(device):
    yield "per_element", _inputs(device, (2, 3, 96), torch.bfloat16, False)
    yield "row_fp16", _inputs(device, (11, 80), torch.float16, True)
    yield "full_fp32", _inputs(device, (9, 64), torch.float32, False)
    yield "empty", _inputs(device, (2, 0, 128), torch.float16, True)
    yield "benchmark", _inputs(device, (1, 1024, 2048), torch.bfloat16, True)


def invalid_cases(device):
    r, u, g = _inputs(device, (4, 3, 32), torch.bfloat16, False)
    yield (r, u, g[:2]), ValueError
    yield (r, u.float(), g), ValueError
    yield (r, u, g.transpose(0, 1).contiguous().transpose(0, 1)), ValueError
