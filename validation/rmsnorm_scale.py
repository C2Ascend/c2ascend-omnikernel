"""BF16 RMSNorm with a scale vector shared by consecutive flattened rows."""

import torch


TOLERANCES = {torch.bfloat16: (0.02, 0.02)}


def reference(x, weight, scale, eps):
    values = x.float()
    inverse = (values.square().mean(-1, keepdim=True) + eps).rsqrt()
    weighted = (values * inverse).bfloat16() * weight
    groups = scale.reshape(-1, 1, x.size(-1))
    grouped = weighted.reshape(groups.size(0), -1, x.size(-1))
    return (grouped * groups).reshape_as(x)


def cases(device):
    options = dict(device=device, dtype=torch.bfloat16)
    for label, rows, groups, d in (
        ("one_row", 1, 1, 64),
        ("strided", 6, 2, 191),
        ("split", 64, 64, 1536),
        ("wide", 3, 1, 4608),
        ("benchmark", 1024, 2, 2048),
        ("block_boundary", 2, 1, 4096),
        ("wide_tail", 4, 2, 4097),
        ("max_width", 2, 2, 8192),
    ):
        step = 2 if label in ("strided", "wide_tail") else 1
        x = torch.randn(rows, d * step, **options)[:, ::step]
        scale = torch.randn(groups, d * step, **options)[:, ::step]
        yield label, (x, torch.randn(d, **options), scale, 1e-6)


def invalid_cases(device):
    _, (x, weight, scale, eps) = next(cases(device))
    yield (x.float(), weight, scale, eps), None
    yield (x, weight, scale.expand(2, -1), eps), None
    yield (x, weight.repeat(2)[::2], scale, eps), None
