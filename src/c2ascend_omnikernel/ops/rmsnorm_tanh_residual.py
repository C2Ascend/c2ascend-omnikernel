import math

import torch
import triton
import triton.language as tl


@triton.jit
def _tanh(g):
    a = tl.abs(g)
    e = tl.exp(-2.0 * g)
    t = 2.0 / (1.0 + e) - 1.0
    return tl.where(a < 0.01, g, t)


@triton.jit
def _base(row, SH: tl.constexpr, ST: tl.constexpr):
    offset = tl.full((), 0, tl.int64)
    for j in tl.static_range(len(SH) - 1, -1, -1):
        offset += (row % SH[j]).to(tl.int64) * ST[j]
        row = row // SH[j]
    return offset


@triton.jit
def _strided(
    X,
    G,
    R,
    W,
    Y,
    M: tl.constexpr,
    D: tl.constexpr,
    REPEAT: tl.constexpr,
    SH: tl.constexpr,
    XS: tl.constexpr,
    GSH: tl.constexpr,
    GS: tl.constexpr,
    RS: tl.constexpr,
    WS: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
):
    c = tl.arange(0, B)
    w = tl.load(W + c * WS, c < D, 0).to(tl.float32)
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        x = tl.load(X + _base(row, SH, XS) + c * XS[len(SH)], c < D, 0).to(tl.float32)
        g = tl.load(G + _base(row // REPEAT, GSH, GS) + c * GS[len(GSH)], c < D, 0).to(tl.float32)
        r = tl.load(R + _base(row, SH, RS) + c * RS[len(SH)], c < D, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        norm = (x * inv).to(tl.bfloat16).to(tl.float32)
        norm = (norm * w).to(tl.bfloat16).to(tl.float32)
        gate = _tanh(g).to(tl.bfloat16).to(tl.float32)
        product = (gate * norm).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + row * D + c, r + product, c < D)


@triton.jit
def _row(X, G, R, W, Y, D: tl.constexpr, REPEAT: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, B)
    x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    norm = (x * inv).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + c, c < D, 0).to(tl.float32)
    norm = (norm * w).to(tl.bfloat16).to(tl.float32)
    g = tl.load(G + row // REPEAT * D + c, c < D, 0).to(tl.float32)
    gate = _tanh(g).to(tl.bfloat16).to(tl.float32)
    product = (gate * norm).to(tl.bfloat16).to(tl.float32)
    r = tl.load(R + row * D + c, c < D, 0).to(tl.float32)
    tl.store(Y + row * D + c, r + product, c < D)


def rmsnorm_tanh_residual(x, gate, residual, weight, eps):
    """Add a row-broadcast, tanh-gated RMSNorm update to a BF16 residual."""
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not x.ndim or not gate.ndim or not x.shape[-1]:
        return None
    d = x.shape[-1]
    if residual.shape != x.shape or weight.shape != (d,) or gate.shape[-1] != d:
        return None
    tensors = (x, gate, residual, weight)
    if x.device.type != "npu" or any(
        t.device != x.device or t.dtype != torch.bfloat16 for t in tensors
    ):
        return None
    m = x.numel() // d
    groups = gate.numel() // d
    if not groups or m % groups:
        return None
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if m == 0:
        return out
    repeat = m // groups
    b = 1 << (d - 1).bit_length()
    warps = 4
    if m <= 65535 and all(t.is_contiguous() for t in tensors):
        if m >= 1024:
            if b <= 2048:
                _paired.run(
                    x,
                    gate,
                    residual,
                    weight,
                    out,
                    m,
                    d,
                    repeat,
                    eps,
                    b,
                    grid=(40,),
                    warmup=False,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                _persistent.run(
                    x,
                    gate,
                    residual,
                    weight,
                    out,
                    m,
                    d,
                    repeat,
                    eps,
                    b,
                    grid=(40,),
                    warmup=False,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
        else:
            _row.run(
                x,
                gate,
                residual,
                weight,
                out,
                d,
                repeat,
                eps,
                b,
                grid=(m,),
                warmup=False,
                num_warps=warps,
                enable_fp_fusion=False,
            )
    else:
        _strided.run(
            x,
            gate,
            residual,
            weight,
            out,
            m,
            d,
            repeat,
            tuple(x.shape[:-1]),
            tuple(x.stride()),
            tuple(gate.shape[:-1]),
            tuple(gate.stride()),
            tuple(residual.stride()),
            weight.stride(0),
            eps,
            b,
            num_warps=warps,
            enable_fp_fusion=False,
            grid=(min(m, 65535),),
            warmup=False,
        )
    return out


@triton.jit
def _persistent(
    X,
    G,
    R,
    W,
    Y,
    M: tl.constexpr,
    D: tl.constexpr,
    REPEAT: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
):
    c = tl.arange(0, B)
    w = tl.load(W + c, c < D, 0).to(tl.float32)
    for row in range(tl.program_id(0), M, tl.num_programs(0)):
        x = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        norm = (x * inv).to(tl.bfloat16).to(tl.float32)
        norm = (norm * w).to(tl.bfloat16).to(tl.float32)
        g = tl.load(G + row // REPEAT * D + c, c < D, 0).to(tl.float32)
        t = _tanh(g).to(tl.bfloat16).to(tl.float32)
        product = (t * norm).to(tl.bfloat16).to(tl.float32)
        r = tl.load(R + row * D + c, c < D, 0).to(tl.float32)
        tl.store(Y + row * D + c, r + product, c < D)


@triton.jit
def _paired(
    X,
    G,
    R,
    W,
    Y,
    M: tl.constexpr,
    D: tl.constexpr,
    REPEAT: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
):
    c = tl.arange(0, B)
    w = tl.load(W + c, c < D, 0).to(tl.float32)
    for row in range(2 * tl.program_id(0), M, 2 * tl.num_programs(0)):
        x0 = tl.load(X + row * D + c, c < D, 0).to(tl.float32)
        x1 = tl.load(X + (row + 1) * D + c, (row + 1 < M) & (c < D), 0).to(tl.float32)
        inv0 = tl.rsqrt(tl.sum(x0 * x0, 0) / D + EPS)
        inv1 = tl.rsqrt(tl.sum(x1 * x1, 0) / D + EPS)
        n0 = (x0 * inv0).to(tl.bfloat16).to(tl.float32)
        n1 = (x1 * inv1).to(tl.bfloat16).to(tl.float32)
        n0 = (n0 * w).to(tl.bfloat16).to(tl.float32)
        n1 = (n1 * w).to(tl.bfloat16).to(tl.float32)
        g0 = tl.load(G + row // REPEAT * D + c, c < D, 0).to(tl.float32)
        g1 = tl.load(G + (row + 1) // REPEAT * D + c, (row + 1 < M) & (c < D), 0).to(tl.float32)
        t0 = _tanh(g0).to(tl.bfloat16).to(tl.float32)
        t1 = _tanh(g1).to(tl.bfloat16).to(tl.float32)
        p0 = (t0 * n0).to(tl.bfloat16).to(tl.float32)
        p1 = (t1 * n1).to(tl.bfloat16).to(tl.float32)
        r0 = tl.load(R + row * D + c, c < D, 0).to(tl.float32)
        r1 = tl.load(R + (row + 1) * D + c, (row + 1 < M) & (c < D), 0).to(tl.float32)
        tl.store(Y + row * D + c, r0 + p0, c < D)
        tl.store(Y + (row + 1) * D + c, r1 + p1, (row + 1 < M) & (c < D))
