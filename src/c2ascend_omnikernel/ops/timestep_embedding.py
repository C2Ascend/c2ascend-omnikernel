import math

import torch
import triton
import triton.language as tl


@triton.jit
def _embedding(
    T,
    O,
    H: tl.constexpr,
    S: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    FLIP: tl.constexpr,
    B: tl.constexpr,
):
    for p in range(tl.program_id(0), N, tl.num_programs(0)):
        row = p // C
        i = (p % C) * B + tl.arange(0, B)
        t = tl.load(T + row * S).to(tl.float32)
        exponent = (i.to(tl.float32) * L) / D
        angle = (SCALE * t) * tl.exp(exponent)
        sin = tl.sin(angle)
        cos = tl.cos(angle)
        if FLIP:
            tl.store(O + row * (2 * H) + i, cos, i < H)
            tl.store(O + row * (2 * H) + H + i, sin, i < H)
        else:
            tl.store(O + row * (2 * H) + i, sin, i < H)
            tl.store(O + row * (2 * H) + H + i, cos, i < H)


def timestep_embedding(t, dim, flip_sin_to_cos, downscale_freq_shift, scale, max_period):
    """Encode each timestep into two FP32 half-width sinusoidal bands."""
    if t.ndim != 1 or t.device.type != "npu":
        raise ValueError("expected a vector of timesteps on an Ascend NPU")
    if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("t must be FP32, FP16 or BF16")
    if not isinstance(dim, int) or dim <= 0 or dim % 2:
        raise ValueError("dim must be a positive even integer")
    if not isinstance(flip_sin_to_cos, bool):
        raise ValueError("flip_sin_to_cos must be a bool")
    if not all(math.isfinite(value) for value in (downscale_freq_shift, scale, max_period)):
        raise ValueError("scale, max_period and downscale_freq_shift must be finite")
    if max_period <= 0 or dim // 2 == downscale_freq_shift:
        raise ValueError("max_period must be positive and the frequency denominator nonzero")
    n = t.numel()
    h = dim // 2
    out = torch.empty((n, dim), dtype=torch.float32, device=t.device)
    if n == 0:
        return out
    b = 256
    c = triton.cdiv(h, b)
    count = n * c
    _embedding[(min(count, 40),)](
        t,
        out,
        h,
        t.stride(0),
        c,
        count,
        -math.log(max_period),
        h - downscale_freq_shift,
        scale,
        flip_sin_to_cos,
        b,
        enable_fp_fusion=False,
    )
    return out
