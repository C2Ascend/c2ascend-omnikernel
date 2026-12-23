import torch
import triton
import triton.language as tl


@triton.jit
def _norm(
    X,
    W,
    Y,
    S: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    X3: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
):
    col = tl.arange(0, 128)
    w = tl.load(W + col).to(tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(R, BR), tl.num_programs(0)):
        row = tile * BR + tl.arange(0, BR)
        if CONTIGUOUS:
            offset = row[:, None] * 128 + col[None, :]
        else:
            offset = (
                row[:, None] // (S * H) * X0
                + row[:, None] // H % S * X1
                + row[:, None] % H * X2
                + col[None, :] * X3
            )
        if R % BR == 0:
            x = tl.load(X + offset).to(tl.float32)
        else:
            x = tl.load(X + offset, row[:, None] < R, 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 128) + EPS)
        norm = (x * inv[:, None]).to(Y.dtype.element_ty).to(tl.float32)
        if R % BR == 0:
            tl.store(Y + row[:, None] * 128 + col[None, :], norm * w[None, :])
        else:
            tl.store(
                Y + row[:, None] * 128 + col[None, :],
                norm * w[None, :],
                row[:, None] < R,
            )


def zimage_qk_rmsnorm(x, weight, eps):
    """Normalize one BF16 Q or K slice per head, preserving the fused input view."""
    if x.ndim != 4:
        raise ValueError("x must have shape [B, S, H, D]")
    b, s, h, d = x.shape
    if d != 128 or not weight.is_contiguous():
        return None
    if x.device.type != "npu" or x.device != weight.device:
        raise ValueError("x and weight must be on the same Ascend NPU")
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("x and weight must be BF16")
    if weight.shape != (d,) or eps <= 0:
        raise ValueError("weight must have shape [128] and eps must be positive")
    if x.numel() and (x.stride(-1) != 1 or x.stride(-2) != d):
        raise ValueError("each token must contain tightly packed heads")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rows = b * s * h
    if rows:
        _norm[(min(triton.cdiv(rows, 64), 40),)](
            x,
            weight,
            out,
            s,
            h,
            rows,
            *x.stride(),
            eps,
            64,
            x.is_contiguous(),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
