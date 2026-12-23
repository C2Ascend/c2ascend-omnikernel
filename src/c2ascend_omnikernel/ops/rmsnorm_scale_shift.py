import math

import torch
import triton
import triton.language as tl


@triton.jit
def _row_vector(X, W, S, H, Y, L: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr):
    batch = tl.program_id(1)
    c = tl.arange(0, D)
    w = tl.load(W + c).to(tl.float32)
    scale = tl.load(S + batch * D + c).to(tl.float32)
    shift = tl.load(H + batch * D + c).to(tl.float32)
    gain = (scale + 1.0).to(tl.bfloat16).to(tl.float32)
    for row in range(tl.program_id(0), L, tl.num_programs(0)):
        x = tl.load(X + (batch * L + row) * D + c).to(tl.float32)
        variance = tl.sum(x * x, 0) / D
        if variance == float("inf"):
            variance = tl.sum(x * x / D, 0)
        inv = _range_rsqrt(variance + EPS, EPS)
        norm = (x * inv * w).to(tl.bfloat16).to(tl.float32)
        product = (norm * gain).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + (batch * L + row) * D + c, product + shift)


@triton.jit
def _range_rsqrt(variance, EPS: tl.constexpr):
    if EPS < 1.1754943508222875e-38:
        subnormal = (variance > 0.0) & (variance < 1.1754943508222875e-38)
        scaled = tl.where(subnormal, variance * 16777216.0, variance)
        inv = tl.rsqrt(scaled)
        return tl.where(subnormal, inv * 4096.0, inv)
    else:
        return tl.rsqrt(variance)


@triton.jit
def _bulk_tail(
    X, W, S, H, Y, L: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, BR: tl.constexpr
):
    batch = tl.program_id(1)
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    c = tl.arange(0, D)
    w = tl.load(W + c).to(tl.float32)
    scale = tl.load(S + batch * D + c).to(tl.float32)
    shift = tl.load(H + batch * D + c).to(tl.float32)
    gain = (scale + 1.0).to(tl.bfloat16).to(tl.float32)
    for base in range(pid * BR, L - L % BR, programs * BR):
        row = base + tl.arange(0, BR)
        x = tl.load(X + (batch * L + row[:, None]) * D + c[None, :]).to(tl.float32)
        variance = tl.sum(x * x, 1) / D
        if tl.max(variance) == float("inf"):
            for r in tl.static_range(BR):
                xr = tl.load(X + (batch * L + base + r) * D + c).to(tl.float32)
                variance = tl.where(tl.arange(0, BR) == r, tl.sum(xr * xr / D, 0), variance)
        inv = _range_rsqrt(variance + EPS, EPS)
        norm = (x * inv[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
        product = (norm * gain[None, :]).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + (batch * L + row[:, None]) * D + c[None, :], product + shift[None, :])
    if L % BR != 0:
        for row in range(L - L % BR + pid, L, programs):
            x = tl.load(X + (batch * L + row) * D + c).to(tl.float32)
            variance = tl.sum(x * x, 0) / D
            if variance == float("inf"):
                variance = tl.sum(x * x / D, 0)
            inv = _range_rsqrt(variance + EPS, EPS)
            norm = (x * inv * w).to(tl.bfloat16).to(tl.float32)
            product = (norm * gain).to(tl.bfloat16).to(tl.float32)
            tl.store(Y + (batch * L + row) * D + c, product + shift)


def _dense_solution(x, weight, scale, shift, eps):
    b, s, d = x.shape
    y = torch.empty_like(x)
    if b * s:
        if s % 8:
            _row_vector.run(
                x,
                weight,
                scale,
                shift,
                y,
                s,
                d,
                float(eps),
                grid=(min(s, max(1, 40 // b)), b),
                warmup=False,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        else:
            br = 2 if d > 2048 else 8
            _bulk_tail.run(
                x,
                weight,
                scale,
                shift,
                y,
                s,
                d,
                float(eps),
                br,
                grid=(min(triton.cdiv(s, br), max(1, 40 // b)), b),
                warmup=False,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return y


@triton.jit
def _copy_strided(X, Y, L: tl.constexpr, D: tl.constexpr, XS: tl.constexpr):
    batch = tl.program_id(1)
    c = tl.arange(0, D)
    for row in range(tl.program_id(0), L, tl.num_programs(0)):
        v = tl.load(X + batch * XS[0] + row * XS[1] + c * XS[2])
        tl.store(Y + (batch * L + row) * D + c, v)


def _copy_solution(x, weight, scale, shift, eps):
    b, s, d = x.shape
    tensors = []
    for value in (x, weight.reshape(1, 1, d), scale, shift):
        copied = torch.empty(value.shape, dtype=value.dtype, device=value.device)
        _copy_strided.run(
            value,
            copied,
            value.shape[1],
            d,
            tuple(value.stride()),
            grid=(min(value.shape[1], 40), value.shape[0]),
            warmup=False,
            num_warps=4,
            num_stages=1,
        )
        tensors.append(copied)
    return _dense_solution(tensors[0], tensors[1].reshape(d), tensors[2], tensors[3], eps)


def rmsnorm_scale_shift(x, weight, scale, shift, eps):
    """Apply per-batch BF16 scale and shift after FP32 weighted RMSNorm."""
    if x.ndim != 3 or x.shape[-1] not in (2048, 4096):
        raise ValueError("x must have shape [B, S, D] with D equal to 2048 or 4096")
    b, _, d = x.shape
    if weight.shape != (d,) or scale.shape != (b, 1, d) or shift.shape != scale.shape:
        raise ValueError("expected weight [D] and scale and shift [B, 1, D]")
    tensors = (x, weight, scale, shift)
    if x.device.type != "npu" or any(
        t.device != x.device or t.dtype != torch.bfloat16 for t in tensors
    ):
        raise ValueError("all tensors must be BF16 on the same Ascend NPU")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not x.numel():
        return x.new_empty(x.shape)
    if (
        x.is_contiguous()
        and weight.is_contiguous()
        and scale.is_contiguous()
        and shift.is_contiguous()
    ):
        return _dense_solution(x, weight, scale, shift, eps)
    return _copy_solution(x, weight, scale, shift, eps)
