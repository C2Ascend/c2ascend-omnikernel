import math

import torch
import triton
import triton.language as tl


@triton.jit
def _crow(
    X,
    W,
    Bias,
    S0,
    T0,
    G0,
    S1,
    T1,
    G1,
    I,
    Y,
    G,
    row,
    b,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HW: tl.constexpr,
    HB: tl.constexpr,
):
    c = tl.arange(0, BLOCK)
    m = c < C
    v = tl.load(X + row * C + c, m, other=0).to(tl.float32)
    mean = tl.sum(v, 0) / C
    centered = tl.where(m, v - mean, 0.0)
    var = tl.sum(centered * centered, 0) / C
    z = centered * tl.rsqrt(var + EPS)
    if HW:
        z = z * tl.load(W + c, m, other=0).to(tl.float32)
    if HB:
        z = z + tl.load(Bias + c, m, other=0).to(tl.float32)
    sel = tl.load(I + row) != 0
    if sel:
        scale = tl.load(S1 + b * C + c, m, other=0).to(tl.float32)
        shift = tl.load(T1 + b * C + c, m, other=0).to(tl.float32)
        gate = tl.load(G1 + b * C + c, m, other=0).to(tl.float32)
    else:
        scale = tl.load(S0 + b * C + c, m, other=0).to(tl.float32)
        shift = tl.load(T0 + b * C + c, m, other=0).to(tl.float32)
        gate = tl.load(G0 + b * C + c, m, other=0).to(tl.float32)
    tl.store(Y + row * C + c, z * (1.0 + scale) + shift, m)
    tl.store(G + row * C + c, gate, m)


@triton.jit
def _plain(
    X, S0, T0, G0, S1, T1, G1, I, Y, G, LC: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    _crow(
        X,
        X,
        X,
        S0,
        T0,
        G0,
        S1,
        T1,
        G1,
        I,
        Y,
        G,
        row,
        row // (LC >> 16),
        LC & 65535,
        EPS,
        BLOCK,
        False,
        False,
    )


@triton.jit
def _plain_many(
    X,
    S0,
    T0,
    G0,
    S1,
    T1,
    G1,
    I,
    Y,
    G,
    M: tl.constexpr,
    LC: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        _crow(
            X,
            X,
            X,
            S0,
            T0,
            G0,
            S1,
            T1,
            G1,
            I,
            Y,
            G,
            row,
            row // (LC >> 16),
            LC & 65535,
            EPS,
            BLOCK,
            False,
            False,
        )


@triton.jit
def _affine(
    X,
    W,
    Bias,
    S0,
    T0,
    G0,
    S1,
    T1,
    G1,
    I,
    Y,
    G,
    M: tl.constexpr,
    LC: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HW: tl.constexpr,
    HB: tl.constexpr,
):
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        _crow(
            X,
            W,
            Bias,
            S0,
            T0,
            G0,
            S1,
            T1,
            G1,
            I,
            Y,
            G,
            row,
            row // (LC >> 16),
            LC & 65535,
            EPS,
            BLOCK,
            HW,
            HB,
        )


@triton.jit
def _creuse(
    X,
    S0,
    T0,
    G0,
    S1,
    T1,
    G1,
    I,
    Y,
    G,
    L: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
):
    b = tl.program_id(0) // GROUPS
    group = tl.program_id(0) % GROUPS
    c = tl.arange(0, BLOCK)
    m = c < C
    scale0 = 1.0 + tl.load(S0 + b * C + c, m, other=0).to(tl.float32)
    shift0 = tl.load(T0 + b * C + c, m, other=0).to(tl.float32)
    gate0 = tl.load(G0 + b * C + c, m, other=0)
    scale1 = 1.0 + tl.load(S1 + b * C + c, m, other=0).to(tl.float32)
    shift1 = tl.load(T1 + b * C + c, m, other=0).to(tl.float32)
    gate1 = tl.load(G1 + b * C + c, m, other=0)
    for l in range(group, L, GROUPS):
        row = b * L + l
        v = tl.load(X + row * C + c, m, other=0).to(tl.float32)
        mean = tl.sum(v, 0) / C
        centered = tl.where(m, v - mean, 0.0)
        var = tl.sum(centered * centered, 0) / C
        z = centered * tl.rsqrt(var + EPS)
        sel = tl.load(I + row) != 0
        gain = tl.where(sel, scale1, scale0)
        shift = tl.where(sel, shift1, shift0)
        gate = tl.where(sel, gate1, gate0).to(tl.float32)
        tl.store(Y + row * C + c, z * gain + shift, m)
        tl.store(G + row * C + c, gate, m)


@triton.jit
def _stats(X, base, C: tl.constexpr, XS: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK).to(tl.int64)
    v = tl.load(X + base + c * XS, c < C, other=0).to(tl.float32)
    mean = tl.sum(v, 0) / C
    centered = tl.where(c < C, v - mean, 0.0)
    var = tl.sum(centered * centered, 0) / C
    return mean, tl.rsqrt(var + EPS)


@triton.jit
def _bounded(
    X,
    W,
    Bias,
    S0,
    T0,
    G0,
    S1,
    T1,
    G1,
    I,
    Y,
    G,
    M: tl.constexpr,
    L: tl.constexpr,
    C: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    E0: tl.constexpr,
    E1: tl.constexpr,
    F0: tl.constexpr,
    F1: tl.constexpr,
    IS0: tl.constexpr,
    IS1: tl.constexpr,
    WS: tl.constexpr,
    BS: tl.constexpr,
    HW: tl.constexpr,
    HB: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, 256).to(tl.int64)
    for row in range(tl.program_id(0).to(tl.int64), M, tl.num_programs(0).to(tl.int64)):
        b = row // L
        l = row % L
        base = b * XS0 + l * XS1
        mean, inv = _stats(X, base, C, XS2, EPS, BLOCK)
        sel = tl.load(I + b * IS0 + l * IS1) != 0
        for tile in range(tl.cdiv(C, 256)):
            c = tile * 256 + lane
            v = tl.load(X + base + c * XS2, c < C, other=0).to(tl.float32)
            z = (v - mean) * inv
            if HW:
                z = z * tl.load(W + c * WS, c < C, other=0).to(tl.float32)
            if HB:
                z = z + tl.load(Bias + c * BS, c < C, other=0).to(tl.float32)
            if sel:
                scale = tl.load(S1 + b * D0 + c * D1, c < C, other=0).to(tl.float32)
                shift = tl.load(T1 + b * E0 + c * E1, c < C, other=0).to(tl.float32)
                gate = tl.load(G1 + b * F0 + c * F1, c < C, other=0).to(tl.float32)
            else:
                scale = tl.load(S0 + b * A0 + c * A1, c < C, other=0).to(tl.float32)
                shift = tl.load(T0 + b * B0 + c * B1, c < C, other=0).to(tl.float32)
                gate = tl.load(G0 + b * C0 + c * C1, c < C, other=0).to(tl.float32)
            tl.store(Y + row * C + c, z * (1.0 + scale) + shift, c < C)
            tl.store(G + row * C + c, gate, c < C)


def _validate(x, weight, bias, params, index, eps):
    if not x.is_contiguous() or x.ndim != 3 or not x.shape[-1]:
        raise ValueError("x must be contiguous with shape [B, L, C] and C > 0")
    b, length, c = x.shape
    if c * x.element_size() > 64 * 1024:
        raise ValueError("each input row must fit in 64 KiB")
    if any(t.shape != (b, c) for t in params):
        raise ValueError("each scale, shift and gate must have shape [B, C]")
    if index.shape != (b, length) or index.dtype not in (
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError("index must be a boolean or integer tensor of shape [B, L]")
    affine = tuple(t for t in (weight, bias) if t is not None)
    if any(t.shape != (c,) for t in affine):
        raise ValueError("weight and bias must have shape [C] or be None")
    values = (x, *params, *affine)
    if any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32) for t in values):
        raise ValueError("the input and modulation tensors must be FP16, BF16 or FP32")
    if x.device.type != "npu" or any(t.device != x.device for t in (*values, index)):
        raise ValueError("all tensors must be on the same Ascend NPU")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")


def layernorm_scale_shift_gate_select01(
    x, weight, bias, scale0, shift0, gate0, scale1, shift1, gate1, index, eps
):
    """Normalize tokens and return the modulated tensor and its selected gate."""
    params = (scale0, shift0, gate0, scale1, shift1, gate1)
    _validate(x, weight, bias, params, index, eps)
    b, length, c = x.shape
    rows = b * length
    out, gate_out = torch.empty_like(x), torch.empty_like(x)
    if not rows:
        return out, gate_out

    block = triton.next_power_of_2(c)
    options = dict(num_warps=4, num_stages=1, enable_fp_fusion=False)
    plain = (x, *params, index, out, gate_out)
    w = weight if weight is not None else x
    offset = bias if bias is not None else x
    has_affine = (weight is not None, bias is not None)
    lc = length * 65536 + c
    if not all(t.is_contiguous() for t in (w, offset, *params, index)):
        _bounded[(min(rows, 40),)](
            x,
            w,
            offset,
            *params,
            index,
            out,
            gate_out,
            rows,
            length,
            c,
            *x.stride(),
            *scale0.stride(),
            *shift0.stride(),
            *gate0.stride(),
            *scale1.stride(),
            *shift1.stride(),
            *gate1.stride(),
            *index.stride(),
            w.stride(0) if weight is not None else 0,
            offset.stride(0) if bias is not None else 0,
            *has_affine,
            float(eps),
            block,
            **options,
        )
    elif any(has_affine):
        _affine[(min(rows, 40),)](
            x,
            w,
            offset,
            *params,
            index,
            out,
            gate_out,
            rows,
            lc,
            float(eps),
            block,
            *has_affine,
            **options,
        )
    elif (
        2048 < c <= 4096
        and b <= 65535
        and length >= 1024
        and all(t.dtype == torch.bfloat16 for t in (x, *params))
    ):
        groups = min(length, max(1, 40 // b), 65535 // b)
        _creuse[(b * groups,)](*plain, length, c, float(eps), block, groups, **options)
    elif rows <= 40:
        _plain[(rows,)](*plain, lc, float(eps), block, **options)
    else:
        _plain_many[(40,)](*plain, rows, lc, float(eps), block, **options)
    return out, gate_out
