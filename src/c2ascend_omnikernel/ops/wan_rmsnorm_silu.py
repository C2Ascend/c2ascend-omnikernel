import math

import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(
    x_ptr,
    g_ptr,
    b_ptr,
    o_ptr,
    n_rows,
    scale,
    eps,
    B: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    XS3: tl.constexpr,
    XS4: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    OS2: tl.constexpr,
    OS3: tl.constexpr,
    OS4: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    PACKED: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    cmask = cols < C
    gamma = tl.load(g_ptr + cols * GS, mask=cmask, other=0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(b_ptr + cols * BS, mask=cmask, other=0).to(tl.float32)
    tiles = tl.cdiv(n_rows, ROWS)
    for tile in tl.range(tl.program_id(0), tiles, tl.num_programs(0), num_stages=1):
        if PACKED:
            row_ids = tile.to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
            mask = (row_ids[:, None] < n_rows) & cmask[None, :]
            offsets = row_ids[:, None] * C + cols[None, :]
            x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
            norm = tl.sqrt(tl.sum(x * x, axis=1))
            inv = 1.0 / tl.maximum(norm, eps)
            y = x * inv[:, None] * scale * gamma[None, :]
            if HAS_BIAS:
                y = y + bias[None, :]
            y = y * tl.sigmoid(y)
            tl.store(o_ptr + offsets, y.to(o_ptr.dtype.element_ty), mask=mask)
        else:
            for r in tl.range(0, ROWS):
                row = tile.to(tl.int64) * ROWS + r
                live = row < n_rows
                ww = row % W
                tmp = row // W
                hh = tmp % H
                tmp = tmp // H
                tt = tmp % T
                bb = tmp // T
                x_addr = bb * XS0 + tt * XS2 + hh * XS3 + ww * XS4
                o_addr = bb * OS0 + tt * OS2 + hh * OS3 + ww * OS4
                x = tl.load(x_ptr + x_addr + cols * XS1, mask=cmask & live, other=0).to(tl.float32)
                norm = tl.sqrt(tl.sum(x * x, axis=0))
                inv = 1.0 / tl.maximum(norm, eps)
                y = x * inv * scale * gamma
                if HAS_BIAS:
                    y = y + bias
                y = y * tl.sigmoid(y)
                tl.store(
                    o_ptr + o_addr + cols * OS1, y.to(o_ptr.dtype.element_ty), mask=cmask & live
                )


def wan_rmsnorm_silu(x, gamma, bias, rms_scale, eps):
    """Normalize WAN VAE channels and apply affine and SiLU, preserving strides."""
    if x.ndim != 5 or not x.is_contiguous(memory_format=torch.channels_last_3d):
        raise ValueError("x must be a channels_last_3d tensor of shape [B, C, T, H, W]")
    b, c, t, h, w = x.shape
    if not 0 < c <= 1024 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected 1 to 1024 channels and float16, bfloat16 or float32")
    if x.device.type != "npu":
        raise ValueError("x must be on an NPU")
    for param in (gamma,) if bias is None else (gamma, bias):
        if (
            param.device != x.device
            or param.shape != (c,)
            or param.dtype not in (x.dtype, torch.float32)
        ):
            raise ValueError(
                "gamma and optional bias must be [C] on x's device with x.dtype or float32"
            )
    scale = math.sqrt(c) if rms_scale is None else float(rms_scale)
    if not math.isfinite(scale) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("rms_scale and eps must be finite, with eps positive")
    out_dtype = torch.promote_types(x.dtype, gamma.dtype)
    out = torch.empty_strided(tuple(x.shape), tuple(x.stride()), dtype=out_dtype, device=x.device)
    n_rows = b * t * h * w
    if n_rows == 0:
        return out
    block = triton.next_power_of_2(int(c))
    rows = max(4, min(32, 4096 // block))
    tiles = triton.cdiv(n_rows, rows)
    programs = min(tiles, 32768)
    packed = (
        x.stride(1) == 1
        and out.stride(1) == 1
        and x.stride(4) == c
        and out.stride(4) == c
        and x.stride(3) == w * c
        and out.stride(3) == w * c
        and x.stride(2) == h * w * c
        and out.stride(2) == h * w * c
        and x.stride(0) == t * h * w * c
        and out.stride(0) == t * h * w * c
    )
    has_bias = bias is not None
    bias_arg = bias if has_bias else gamma
    _kernel[(programs,)](
        x,
        gamma,
        bias_arg,
        out,
        n_rows,
        scale,
        float(eps),
        B=b,
        C=c,
        T=t,
        H=h,
        W=w,
        XS0=x.stride(0),
        XS1=x.stride(1),
        XS2=x.stride(2),
        XS3=x.stride(3),
        XS4=x.stride(4),
        OS0=out.stride(0),
        OS1=out.stride(1),
        OS2=out.stride(2),
        OS3=out.stride(3),
        OS4=out.stride(4),
        GS=gamma.stride(0),
        BS=bias_arg.stride(0),
        PACKED=packed,
        HAS_BIAS=has_bias,
        BLOCK=block,
        ROWS=rows,
        num_warps=8 if rows * block >= 2048 else 4,
    )
    return out
