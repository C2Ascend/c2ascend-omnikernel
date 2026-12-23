import math

import torch
import triton
import triton.language as tl


@triton.jit
def _late_weight(
    X, W, Y, M: tl.constexpr, D: tl.constexpr, E: tl.constexpr, R: tl.constexpr, B: tl.constexpr
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, B)
    offsets = rows[:, None] * D + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < D)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + E)
    normalized = x * rstd[:, None]
    w = tl.load(W + cols, cols < D, 0).to(tl.float32)
    tl.store(Y + offsets, normalized * w[None, :], valid)


@triton.jit(do_not_specialize=["X", "W", "Y"])
def _compact_loop1(X, W, Y, M: tl.constexpr, D: tl.constexpr, E: tl.constexpr):
    B: tl.constexpr = triton.next_power_of_2(D)
    CAP: tl.constexpr = 1 if B >= 16384 else 16384 // B if B >= 1024 else 16
    SMALL: tl.constexpr = 4 if B <= 2048 else 2
    R: tl.constexpr = CAP if M >= 512 or CAP < SMALL else SMALL
    cols = tl.arange(0, B)
    w = tl.load(W + cols, cols < D, 0).to(tl.float32)
    for block in range(tl.program_id(0), tl.cdiv(M, R), tl.num_programs(0)):
        rows = block * R + tl.arange(0, R)
        offsets = rows[:, None] * D + cols[None, :]
        valid = (rows[:, None] < M) & (cols[None, :] < D)
        x = tl.load(X + offsets, valid, 0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x, 1) / D + E)[:, None] * w[None, :]
        tl.store(Y + offsets, y, valid)


@triton.jit(do_not_specialize=["X", "W", "Y"])
def _small_no_m(X, W, Y, D: tl.constexpr, E: tl.constexpr):
    B: tl.constexpr = triton.next_power_of_2(D)
    rows = tl.program_id(0) + tl.arange(0, 1)
    cols = tl.arange(0, B)
    offsets = rows[:, None] * D + cols[None, :]
    valid = tl.broadcast_to(cols[None, :] < D, (1, B))
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    w = tl.load(W + cols, cols < D, 0).to(tl.float32)
    result = x * tl.rsqrt(tl.sum(x * x, 1) / D + E)[:, None] * w[None, :]
    tl.store(Y + offsets, result, valid)


def one_pass_rms_norm(x, w, eps):
    """Normalize the last axis with FP32 accumulation and one output rounding."""
    if not x.ndim or not x.shape[-1] or w.shape != (x.shape[-1],):
        raise ValueError("x must have a positive last dimension D and w must have shape [D]")
    if x.device.type != "npu" or x.device != w.device:
        raise ValueError("x and w must be on the same Ascend NPU")
    supported = (torch.bfloat16, torch.float16, torch.float32)
    if x.dtype not in supported or w.dtype not in supported:
        raise ValueError("x and w must be BF16, FP16 or FP32")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    values = x.contiguous()
    weights = w.contiguous()
    out = torch.empty_like(values)
    d = values.shape[-1]
    m = values.numel() // d
    if m == 0:
        return out
    if m < 32 and d <= 4096:
        kernel = _small_no_m
        kernel.run(values, weights, out, d, eps, grid=(m,), warmup=False, num_warps=4, num_stages=1)
        return out
    b = triton.next_power_of_2(d)
    if b > 4096:
        _late_weight.run(
            values,
            weights,
            out,
            m,
            d,
            eps,
            1,
            b,
            grid=(m,),
            warmup=False,
            num_warps=4,
            num_stages=1,
        )
    else:
        cap = min(16, max(1, 16384 // b))
        r = min(4 if b <= 2048 else 2, cap) if m < 512 else cap
        _compact_loop1.run(
            values,
            weights,
            out,
            m,
            d,
            eps,
            grid=(min(40, triton.cdiv(m, r)),),
            warmup=False,
            num_warps=4,
            num_stages=1,
        )
    return out
