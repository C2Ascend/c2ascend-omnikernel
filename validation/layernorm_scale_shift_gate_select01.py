"""Select a per-sample modulation and gate for every token."""

import torch

MEMORY_FORMAT = torch.contiguous_format


def reference(x, weight, bias, scale0, shift0, gate0, scale1, shift1, gate1, index, eps):
    values = x.float()
    centered = values - values.mean(-1, keepdim=True)
    norm = centered * (centered.square().mean(-1, keepdim=True) + eps).rsqrt()
    if weight is not None:
        norm = norm * weight.float()
    if bias is not None:
        norm = norm + bias.float()

    def select(left, right):
        return torch.where(index.ne(0).unsqueeze(-1), right.unsqueeze(1), left.unsqueeze(1))

    gain = 1 + select(scale0.float(), scale1.float())
    offset = select(shift0.float(), shift1.float())
    return (gain * norm + offset).to(x.dtype), select(gate0, gate1).to(x.dtype).contiguous()


def cases(device):
    for label, b, length, c, dtype in (
        ("plain", 1, 1, 64, torch.bfloat16),
        ("weight", 2, 5, 128, torch.float16),
        ("bias", 2, 7, 96, torch.float32),
        ("affine_strided", 2, 13, 257, torch.bfloat16),
        ("benchmark", 1, 1024, 3072, torch.bfloat16),
    ):
        x = torch.randn(b, length, c, dtype=dtype, device=device)
        weight = torch.randn(c, device=device) if label in ("weight", "affine_strided") else None
        bias = torch.randn(c, device=device) if label in ("bias", "affine_strided") else None
        params = torch.randn(6, b, c, dtype=dtype, device=device).unbind()
        index = torch.arange(b * length, device=device, dtype=torch.int32).view(b, length) % 3 - 1
        if label == "affine_strided":
            index = index.t().contiguous().t()
        yield label, (x, weight, bias, *params, index, 1e-5)


def invalid_cases(device):
    _, args = next(cases(device))
    yield (*args[:-2], args[-2].flatten(), args[-1]), ValueError
    yield (args[0], args[0].new_ones(3), *args[2:]), ValueError
