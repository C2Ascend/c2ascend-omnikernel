"""Indexed AdaLN with BF16 rounding at both intermediate boundaries."""

import torch


MEMORY_FORMAT = torch.contiguous_format


def reference(x, shift, scale, indices):
    rows = indices.long()
    factor = (scale[rows].float() + 1).bfloat16()
    product = (x.float() * factor.float()).bfloat16()
    return (product.float() + shift[rows].float()).bfloat16()


def _inputs(device, rows, hidden, index_dtype):
    data = torch.randn(rows + 8, hidden, device=device, dtype=torch.bfloat16)
    indices = torch.randint(4, (rows,), device=device, dtype=index_dtype)
    return data[8:], data[:4], data[4:8], indices


def cases(device):
    yield "tail_i32", _inputs(device, 7, 1025, torch.int32)
    x, shift, scale, _ = _inputs(device, 8, 160, torch.int64)
    indices = torch.tensor([-4, 0, 1, 0, -1, 0, 1, 0], dtype=torch.int64, device=device)
    yield "strided_i64", (x[::2, ::2], shift[:, ::2], scale[:, :80], indices[::2])
    yield "empty_rows", (x[:0], shift, scale, indices[:0])
    yield "benchmark", _inputs(device, 1024, 3072, torch.int64)
    x, shift, scale, indices = _inputs(device, 41, 257, torch.int32)
    yield "broadcast_negative", (x, shift, scale, torch.tensor([-4], device=device).expand(41))
    yield "zero_width", (x[:, :0], shift[:, :0], scale[:, :0], indices)


def invalid_cases(device):
    x, shift, scale, indices = _inputs(device, 4, 64, torch.int64)
    yield (x, shift, scale, indices[:-1]), ValueError
    yield (x, shift, scale, indices + 4), IndexError
    yield (x, shift, scale, indices - 8), IndexError
    wrapped = torch.tensor([2**32 + 1, 1, 2, 3], dtype=torch.int64, device=device)
    yield (x, shift, scale, wrapped), IndexError
    yield (x, shift, scale, -wrapped), IndexError
    yield (x, shift[:0], scale[:0], indices), IndexError
    yield (x[:, :0], shift[:, :0], scale[:, :0], indices + 4), IndexError
