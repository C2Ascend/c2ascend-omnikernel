"""BF16 gated residual with a limited outlier allowance for cancellation."""

import torch


TOLERANCES = {torch.bfloat16: (0.02, 0.02)}


def reference(x, gate, residual, weight, eps):
    values = x.float()
    inverse = (values.square().mean(-1, keepdim=True) + eps).rsqrt()
    weighted = (values * inverse).bfloat16() * weight
    factors = gate.float().tanh().bfloat16().reshape(-1, 1, x.size(-1))
    grouped = weighted.reshape(factors.size(0), -1, x.size(-1))
    return residual + (factors * grouped).reshape_as(x)


def check_close(actual, expected):
    if (
        actual.shape != expected.shape
        or actual.device != expected.device
        or actual.dtype != expected.dtype
    ):
        raise AssertionError("Output shape, device or dtype does not match the reference")
    if not expected.numel():
        return
    atol, rtol = TOLERANCES[expected.dtype]
    error = (actual.float() - expected.float()).abs()
    if not torch.isfinite(error).all():
        raise AssertionError("Non-finite RMSNorm output or reference")
    bad = error > atol + rtol * expected.float().abs()
    count = bad.sum().item()
    if count and (
        count * 10_000 >= expected.numel() or error.masked_fill(~bad, 0).max().item() > 0.1
    ):
        raise AssertionError(f"RMSNorm tolerance exceeded at {count}/{expected.numel()} elements")


def cases(device):
    options = dict(device=device, dtype=torch.bfloat16)
    for label, rows, groups, d in (
        ("zero_gate", 1, 1, 64),
        ("saturated", 6, 2, 193),
        ("strided", 8, 8, 256),
        ("benchmark", 1024, 2, 2048),
    ):
        x = torch.randn(rows, d, **options)
        residual = torch.randn_like(x)
        weight = torch.randn(d, **options)
        gate = torch.randn(groups, d, **options)
        if label == "zero_gate":
            gate.zero_()
        if label == "saturated":
            gate[0].fill_(-8)
            gate[1].fill_(8)
        if label == "strided":
            x = x.t().contiguous().t()
        yield label, (x, gate, residual, weight, 1e-6)


def invalid_cases(device):
    _, (x, gate, residual, weight, eps) = next(cases(device))
    yield (x, gate, residual[:, :-1], weight, eps), None
    yield (x, gate.expand(2, -1), residual, weight, eps), None
    yield (x, gate, residual, weight.float(), eps), None
