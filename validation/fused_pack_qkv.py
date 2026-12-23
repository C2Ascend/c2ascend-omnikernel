"""Shared valid-token indices applied to three padded inputs."""

import torch

EXACT = True


def reference(q, k, v, indices):
    rows = indices.long()
    return tuple(t.flatten(0, 1).index_select(0, rows) for t in (q, k, v))


def cases(device):
    data = torch.randn((3, 2, 5, 3, 7), device=device)
    q, k, v = data.unbind()
    yield "reordered", (q, k, v, torch.tensor([9, 0, 5, 5], device=device))
    idx = torch.tensor([0, 1, 4, 3, 9], dtype=torch.int32, device=device)
    yield "strided", (q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), idx[::2])
    yield "empty", (q, k, v, idx[:0])
    misaligned = torch.randn(3 * 8 + 1, dtype=torch.float16, device=device)[1:]
    yield "offset", (*misaligned.view(3, 1, 2, 1, 4), idx[:2])
    q, k, v = torch.randn((3, 2, 512, 8, 128), device=device, dtype=torch.bfloat16).unbind()
    yield "benchmark", (q, k, v, torch.arange(768, dtype=torch.int32, device=device))
    q, k, v = torch.randn((3, 1, 5, 2, 2051), device=device, dtype=torch.bfloat16).unbind()
    rows = torch.tensor([4, 0, 4], device=device)
    yield "multi_block_tail", (q, k, v, rows)
    yield "zero_width", (q[..., :0], k[..., :0], v[..., :0], rows)
    yield "broadcast_index", (q, k, v, rows[0:1].expand(41))
    if torch.device(device).type == "npu":
        qkv = torch.randn(3, 1, 65536, 8, 64, device=device, dtype=torch.bfloat16)
        random_rows = torch.randint(65536, (65536,), device=device, dtype=torch.int64)
        yield "long_indices", (*qkv.unbind(), random_rows)


def invalid_cases(device):
    x = torch.zeros((1, 2, 1, 4), device=device)
    yield (x, x, x, torch.zeros(2, device=device)), ValueError
    yield (x, x, x[:, :1], torch.tensor([0], device=device)), ValueError
    yield (x, x, x, torch.tensor([2], device=device)), ValueError
    yield (x, x, x, torch.tensor([-1], dtype=torch.int32, device=device)), ValueError
    # A bad index in an early iteration must survive later valid rows on that program.
    wrapped = torch.tensor([2**32 + 1] + [0] * 640, dtype=torch.int64, device=device)
    yield (x, x, x, wrapped), ValueError
    yield (x, x, x, torch.tensor([-(2**63)], device=device)), ValueError
    empty = x[..., :0]
    yield (empty, empty, empty, torch.tensor([2], device=device)), ValueError
    yield (x[:0], x[:0], x[:0], torch.tensor([0], device=device)), ValueError
