import torch
import triton as tr
import triton.language as tl


_POINTERS = ["X", "C", "Y"]
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@tr.jit(do_not_specialize=_POINTERS, do_not_specialize_on_alignment=_POINTERS)
def _pad_contiguous(X, C, Y, G: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    T: tl.constexpr = G[0]
    TC: tl.constexpr = G[1]
    H: tl.constexpr = G[2]
    W: tl.constexpr = G[3]
    OT: tl.constexpr = G[4]
    OH: tl.constexpr = G[5]
    OW: tl.constexpr = G[6]
    WL: tl.constexpr = (OW - W) // 2
    HT: tl.constexpr = (OH - H) // 2
    DL: tl.constexpr = OT - T - TC
    NH: tl.constexpr = (OH + BH - 1) // BH
    NW: tl.constexpr = (OW + BW - 1) // BW
    WORK: tl.constexpr = G[7]
    if DL > 0:
        for pid in range(tl.program_id(0), WORK * DL, tl.num_programs(0)):
            k = pid // NW
            p = k // NH
            bc = p // DL
            t = p % DL + 0
            h = k % NH * BH + tl.arange(0, BH)
            w = pid % NW * BW + tl.arange(0, BW)
            plane = bc * OT + t
            keep = (h < OH)[:, None] & (w < OW)[None, :]
            dst = Y + (plane * OH + h)[:, None] * OW + w[None, :]
            sh = h - HT
            sw = w - WL
            inner = keep & ((sh >= 0) & (sh < H))[:, None] & ((sw >= 0) & (sw < W))[None, :]
            tl.store(dst, tl.zeros([BH, BW], dtype=Y.dtype.element_ty), keep)
    if TC > 0:
        for pid in range(tl.program_id(0), WORK * TC, tl.num_programs(0)):
            k = pid // NW
            p = k // NH
            bc = p // TC
            t = p % TC + DL
            h = k % NH * BH + tl.arange(0, BH)
            w = pid % NW * BW + tl.arange(0, BW)
            plane = bc * OT + t
            keep = (h < OH)[:, None] & (w < OW)[None, :]
            dst = Y + (plane * OH + h)[:, None] * OW + w[None, :]
            sh = h - HT
            sw = w - WL
            inner = keep & ((sh >= 0) & (sh < H))[:, None] & ((sw >= 0) & (sw < W))[None, :]
            src = (bc * TC + t - DL) * H * W + sh[:, None] * W + sw[None, :]
            tl.store(dst, tl.load(C + src, inner, other=0), keep)
    if T > 0:
        for pid in range(tl.program_id(0), WORK * T, tl.num_programs(0)):
            k = pid // NW
            p = k // NH
            bc = p // T
            t = p % T + (DL + TC)
            h = k % NH * BH + tl.arange(0, BH)
            w = pid % NW * BW + tl.arange(0, BW)
            plane = bc * OT + t
            keep = (h < OH)[:, None] & (w < OW)[None, :]
            dst = Y + (plane * OH + h)[:, None] * OW + w[None, :]
            sh = h - HT
            sw = w - WL
            inner = keep & ((sh >= 0) & (sh < H))[:, None] & ((sw >= 0) & (sw < W))[None, :]
            src = (bc * T + t - DL - TC) * H * W + sh[:, None] * W + sw[None, :]
            tl.store(dst, tl.load(X + src, inner, other=0), keep)


@tr.jit(do_not_specialize=_POINTERS, do_not_specialize_on_alignment=_POINTERS)
def _flat_gather(X, C, Y, G: tl.constexpr):
    T: tl.constexpr = G[0]
    TC: tl.constexpr = G[1]
    H: tl.constexpr = G[2]
    W: tl.constexpr = G[3]
    OT: tl.constexpr = G[4]
    OH: tl.constexpr = G[5]
    OW: tl.constexpr = G[6]
    BC: tl.constexpr = G[7]
    WL: tl.constexpr = (OW - W) // 2
    HT: tl.constexpr = (OH - H) // 2
    DL: tl.constexpr = OT - T - TC
    SI: tl.constexpr = tr.next_power_of_2(H * W)
    SO: tl.constexpr = tr.next_power_of_2(OH * OW)
    ix = tl.arange(0, SI)
    iy = tl.arange(0, SO)
    estimate = (iy.to(tl.float32) * (1.0 / OW)).to(tl.int32)
    remainder = iy - estimate * OW
    row = estimate + (remainder >= OW).to(tl.int32) - (remainder < 0).to(tl.int32)
    h = row.to(tl.int32) - HT
    w = iy - row * OW - WL
    keep = iy < OH * OW
    valid = (h >= 0) & (h < H) & (w >= 0) & (w < W)
    gather_index = (h * W + w) & (SI - 1)
    if DL > 0:
        for p in range(tl.program_id(0), BC * DL, tl.num_programs(0)):
            plane = p // DL * OT + p % DL
            tl.store(Y + plane * OH * OW + iy, 0, keep)
    if TC > 0:
        for p in range(tl.program_id(0), BC * TC, tl.num_programs(0)):
            raw_c = tl.load(C + p * H * W + ix, ix < H * W, other=0)
            if raw_c.dtype == tl.bfloat16:
                typed = raw_c.to(tl.float16, bitcast=True)
                gathered = tl.gather(typed, gather_index, 0).to(tl.bfloat16, bitcast=True)
                padded_c = tl.where(valid, gathered, 0)
            else:
                padded_c = tl.where(valid, tl.gather(raw_c, gather_index, 0), 0)
            plane_c = p // TC * OT + p % TC + DL
            tl.store(Y + plane_c * OH * OW + iy, padded_c, keep)
    if T > 0:
        for p in range(tl.program_id(0), BC * T, tl.num_programs(0)):
            raw_x = tl.load(X + p * H * W + ix, ix < H * W, other=0)
            if raw_x.dtype == tl.bfloat16:
                typed = raw_x.to(tl.float16, bitcast=True)
                gathered = tl.gather(typed, gather_index, 0).to(tl.bfloat16, bitcast=True)
                padded_x = tl.where(valid, gathered, 0)
            else:
                padded_x = tl.where(valid, tl.gather(raw_x, gather_index, 0), 0)
            plane_x = p // T * OT + p % T + DL + TC
            tl.store(Y + plane_x * OH * OW + iy, padded_x, keep)


@tr.jit
def _zero_output(Y, N: tl.constexpr, BLOCK: tl.constexpr):
    for tile in range(tl.program_id(0), (N + BLOCK - 1) // BLOCK, tl.num_programs(0)):
        i = tile * BLOCK + tl.arange(0, BLOCK)
        tl.store(Y + i, 0, i < N)


def _check_args(x, cache_x, padding):
    if x.ndim != 5 or not isinstance(cache_x, torch.Tensor) or cache_x.ndim != 5:
        raise ValueError("x and cache_x must have shape [B, C, T, H, W]")
    b, c, t, h, w = x.shape
    cb, cc, tc, ch, cw = cache_x.shape
    if (b, c, h, w) != (cb, cc, ch, cw):
        raise ValueError("x and cache_x may differ in temporal length only")
    if x.device.type != "npu" or cache_x.device != x.device:
        raise ValueError("x and cache_x must share one NPU")
    if x.dtype not in _DTYPES or cache_x.dtype not in _DTYPES:
        raise ValueError("expected float16, bfloat16 or float32")
    if len(padding) != 6 or any(type(p) is not int or p < 0 for p in padding):
        raise ValueError("padding must contain six nonnegative integers")
    wl, wr, ht, hb, front, back = padding
    if wl != wr or ht != hb or back or front < tc:
        raise ValueError(
            "expected symmetric spatial padding, enough front padding and no back padding"
        )
    return (b, c, t + front, h + ht + hb, w + wl + wr), (t, tc, h, w)


def causal_conv3d_cat_pad(x, cache_x, padding):
    """Concatenate cached frames and zero-pad to a dense [B, C, T, H, W] layout."""
    shape, inputs = _check_args(x, cache_x, padding)
    if x.dtype == cache_x.dtype:
        out = x.new_empty(shape)
    else:
        out = x.new_empty(shape, dtype=torch.promote_types(x.dtype, cache_x.dtype))
    n = out.numel()
    if not n:
        return out
    b, c, ot, oh, ow = shape
    _, _, h, w = inputs
    if not h or not w:
        _zero_output[(min(40, (n + 1023) // 1024),)](out, n, 1024)
        return out

    # Normalise strides before masked spatial loads on Ascend.
    if not x.is_contiguous():
        x = x.contiguous()
    if not cache_x.is_contiguous():
        cache_x = cache_x.contiguous()
    bw = max(16, min(1024, 1 << (ow - 1).bit_length()))
    bh = min(1 << (oh - 1).bit_length(), 8192 // bw)
    tiles = b * c * ((oh + bh - 1) // bh) * ((ow + bw - 1) // bw)
    meta = inputs + (ot, oh, ow, tiles)
    grid = (min(40, tiles),)
    if oh <= bh and ow <= bw:
        _flat_gather.run(x, cache_x, out, meta, grid=grid, warmup=False)
    else:
        _pad_contiguous.run(x, cache_x, out, meta, bh, bw, grid=grid, warmup=False)
    return out
