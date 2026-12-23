import torch
import triton
import triton.language as tl


@triton.jit
def _one(
    X,
    Y,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    X3: tl.constexpr,
    EPS: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
):
    c = tl.arange(0, BD)
    for group in range(tl.program_id(0), tl.cdiv(R, BR), tl.num_programs(0)):
        r = group * BR + tl.arange(0, BR)
        offset = (
            r[:, None] // (S * H) * X0
            + r[:, None] // H % S * X1
            + r[:, None] % H * X2
            + c[None, :] * X3
        )
        if R % BR == 0 and D == BD:
            x = tl.load(X + offset).to(tl.float32)
        else:
            x = tl.load(X + offset, (r[:, None] < R) & (c[None, :] < D), 0).to(tl.float32)
        mean = tl.sum(x, 1) / D
        z = tl.where(c[None, :] < D, x - mean[:, None], 0.0)
        var = tl.sum(z * z, 1) / D
        out = z * tl.rsqrt(var[:, None] + EPS)
        if R % BR == 0 and D == BD:
            tl.store(Y + r[:, None] * D + c[None, :], out)
        else:
            tl.store(Y + r[:, None] * D + c[None, :], out, (r[:, None] < R) & (c[None, :] < D))


@triton.jit
def _norm(
    Q,
    K,
    OQ,
    OK,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    Q2: tl.constexpr,
    Q3: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    K3: tl.constexpr,
    EPS: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _one(Q, OQ, S, H, D, R, Q0, Q1, Q2, Q3, EPS, BD, BR)
    else:
        _one(K, OK, S, H, D, R, K0, K1, K2, K3, EPS, BD, BR)


def _strided_run(q, k, eps):
    b, s, h, d = q.shape
    oq = torch.empty_like(q, memory_format=torch.contiguous_format)
    ok = torch.empty_like(k, memory_format=torch.contiguous_format)
    rows = b * s * h
    if rows:
        width = triton.next_power_of_2(d)
        br = 64 if rows >= 8192 and d == width else 4
        grid = (min(triton.cdiv(rows, br), 20), 2)
        _norm.run(
            q,
            k,
            oq,
            ok,
            s,
            h,
            d,
            rows,
            *q.stride(),
            *k.stride(),
            eps,
            width,
            br,
            grid=grid,
            warmup=False,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return oq, ok


@triton.jit
def _unified(
    Q,
    K,
    OQ,
    OK,
    R: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    CONTIG_BLOCKS: tl.constexpr,
):
    BD: tl.constexpr = triton.next_power_of_2(D)
    c = tl.arange(0, BD)
    if CONTIG_BLOCKS:
        start = tl.program_id(0) * tl.cdiv(tl.cdiv(R, BR), tl.num_programs(0))
        stop = tl.minimum(start + tl.cdiv(tl.cdiv(R, BR), tl.num_programs(0)), tl.cdiv(R, BR))
        step = 1
    else:
        start = tl.program_id(0)
        stop = tl.cdiv(R, BR)
        step = tl.num_programs(0)
    for block in range(start, stop, step):
        r = block * BR + tl.arange(0, BR)
        offset = r[:, None] * D + c[None, :]
        if tl.program_id(1) == 0:
            if R % BR == 0 and D == BD:
                x = tl.load(Q + offset).to(tl.float32)
            else:
                x = tl.load(Q + offset, (r[:, None] < R) & (c[None, :] < D), 0).to(tl.float32)
        else:
            if R % BR == 0 and D == BD:
                x = tl.load(K + offset).to(tl.float32)
            else:
                x = tl.load(K + offset, (r[:, None] < R) & (c[None, :] < D), 0).to(tl.float32)
        mean = tl.sum(x, 1) / D
        z = tl.where(c[None, :] < D, x - mean[:, None], 0.0)
        var = tl.sum(z * z, 1) / D
        out = z * tl.rsqrt(var[:, None] + EPS)
        if tl.program_id(1) == 0:
            if R % BR == 0 and D == BD:
                tl.store(OQ + offset, out)
            else:
                tl.store(OQ + offset, out, (r[:, None] < R) & (c[None, :] < D))
        else:
            if R % BR == 0 and D == BD:
                tl.store(OK + offset, out)
            else:
                tl.store(OK + offset, out, (r[:, None] < R) & (c[None, :] < D))


def _unified_run(q, k, eps, br, contiguous_blocks):
    b, s, h, d = q.shape
    rows = b * s * h
    oq = torch.empty_like(q)
    ok = torch.empty_like(k)
    _unified.run(
        q,
        k,
        oq,
        ok,
        rows,
        d,
        eps,
        br,
        contiguous_blocks,
        grid=(min(triton.cdiv(rows, br), 20), 2),
        warmup=False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok


def qk_head_layernorm(q, k, eps):
    """Compute independent per-head LayerNorm for Q and K in a single launch."""
    if q.ndim != 4 or q.shape != k.shape or not q.shape[-1]:
        raise ValueError("q and k must have matching [B, S, H, D] shapes with positive D")
    if q.device.type != "npu" or q.device != k.device:
        raise ValueError("q and k must be on the same Ascend NPU")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or eps <= 0:
        raise ValueError("q and k must be BF16 and eps must be positive")
    if q.numel() and q.is_contiguous() and k.is_contiguous():
        rows = q.numel() // q.shape[-1]
        return _unified_run(q, k, eps, 64 if rows >= 8192 else 16, rows >= 8192)
    return _strided_run(q, k, eps)
