"""Pack QKV in rank order, keeping the three vectors of one head adjacent."""

import torch

EXACT = True
MEMORY_FORMAT = torch.contiguous_format


def reference_inputs(q, k, v, world_size, out):
    """Preallocate a separate reference buffer without touching the kernel's output."""
    return q, k, v, world_size, None if out is None else torch.empty_like(out)


def reference(q, k, v, world_size, out):
    split = (world_size, q.size(1) // world_size)
    grouped = [t.unflatten(1, split).transpose(0, 1) for t in (q, k, v)]
    return torch.cat(grouped, dim=-1, out=out).contiguous()


def cases(device):
    q, k, v = torch.randn(3, 9, 6, 13, device=device).unbind()
    yield "uneven", (q, k, v, 3, None)
    yield "strided", (q[::2], k[::2], v[::2], 1, None)
    out = torch.full((2, 9, 3, 39), torch.nan, device=device)
    yield "reuse", (q, k, v, 2, out)
    yield "empty", (q[:0], k[:0], v[:0], 2, None)
    q, k, v = torch.randn(3, 1024, 16, 128, device=device, dtype=torch.bfloat16).unbind()
    yield "benchmark", (q, k, v, 4, None)
    q, k, v = torch.randn(3, 32, 8, 64, device=device, dtype=torch.float16).unbind()
    yield "aligned_strided", (q[:, ::2], k[:, ::2], v[:, ::2], 2, None)
    offset = torch.empty(3 * q.numel() + 1, device=device, dtype=q.dtype)[1:]
    yield "offset_out", (q, k, v, 2, offset.view(2, 32, 4, 192))
    if torch.device(device).type == "npu":
        q, k, v = torch.randn(3, 8192, 16, 128, device=device, dtype=torch.bfloat16).unbind()
        yield "cann_slice", (q, k, v, 4, None)
        one_head = q.view(131072, 1, 128).as_strided((131072, 1, 128), (128, 1, 1))
        yield "singleton_stride", (one_head, one_head, one_head, 1, None)


def invalid_cases(device):
    x = torch.zeros((4, 2, 8), device=device)
    yield (x, x, x, 3, None), ValueError
    yield (x, x, x, 2, x), ValueError
    yield (x[:, :, ::2], x[:, :, ::2], x[:, :, ::2], 1, None), ValueError
