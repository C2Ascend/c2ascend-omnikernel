"""Restore dense attention output, initializing every padding row to zero."""

import torch

EXACT = True
MEMORY_FORMAT = torch.contiguous_format


def reference(out_unpad, inv_indices, batch_size, seqlen):
    _, heads, width = out_unpad.shape
    dest = out_unpad.new_zeros((batch_size * seqlen, heads, width))
    valid = inv_indices != -1
    dest[valid] = out_unpad[inv_indices[valid].long()]
    return dest.view(batch_size, seqlen, heads, width)


def cases(device):
    x = torch.randn((3, 2, 7), dtype=torch.float16, device=device)
    idx = torch.tensor([2, -1, 1, -1, 1, 0], device=device)
    yield "mixed", (x, idx, 2, 3)
    yield "strided", (x.transpose(1, 2), idx[::2], 1, 3)
    yield "all_padding", (x[:0], torch.full_like(idx, -1), 2, 3)
    yield "empty", (x[:0], idx[:0], 1, 0)
    x = torch.randn((769, 8, 128), dtype=torch.bfloat16, device=device)
    idx = torch.arange(1024, device=device, dtype=torch.int32)
    yield "benchmark", (x, idx.masked_fill(idx >= len(x), -1), 2, 512)


def invalid_cases(device):
    x = torch.ones((2, 3, 8), device=device)
    idx = torch.tensor([-1, 2], device=device)
    yield (x, idx, 1, 3), ValueError
    yield (x, idx, 1, 2), ValueError
    yield (x, idx.float(), 1, 2), ValueError
