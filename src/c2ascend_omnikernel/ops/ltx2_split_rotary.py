import torch
import triton
import triton.language as tl


_POINTERS = ["X", "C", "S", "O"]


@triton.jit(do_not_specialize=_POINTERS, do_not_specialize_on_alignment=_POINTERS)
def _rot(X, C, S, O, META: tl.constexpr):
    BH: tl.constexpr = META[0]
    T: tl.constexpr = META[1]
    H: tl.constexpr = META[2]
    D: tl.constexpr = META[3]
    BT: tl.constexpr = META[4]
    BD: tl.constexpr = META[5]
    NT: tl.constexpr = (T + BT - 1) // BT
    ND: tl.constexpr = (D + BD - 1) // BD
    FULL: tl.constexpr = T % BT == 0 and D % BD == 0
    for tile in range(tl.program_id(0), BH * NT * ND, tl.num_programs(0)):
        bh = tile // (NT * ND)
        t = tile // ND % NT * BT + tl.arange(0, BT)[:, None]
        col = tile % ND * BD + tl.arange(0, BD)[None, :]
        # Keep one head per tile so consecutive table rows are contiguous.
        if BH * (T + BT) * (2 * D) >= 2147483648:
            bh = bh.to(tl.int64)
        xo = ((bh // H * T + t) * H + bh % H) * (2 * D) + col
        co = (bh * T + t) * D + col
        if FULL:
            a = tl.load(X + xo).to(tl.float32)
            b = tl.load(X + xo + D).to(tl.float32)
            c = tl.load(C + co).to(tl.float32)
            s = tl.load(S + co).to(tl.float32)
        else:
            live = (t < T) & (col < D)
            a = tl.load(X + xo, live, 0).to(tl.float32)
            b = tl.load(X + xo + D, live, 0).to(tl.float32)
            c = tl.load(C + co, live, 0).to(tl.float32)
            s = tl.load(S + co, live, 0).to(tl.float32)
        left = (a * c).to(tl.bfloat16).to(tl.float32) - b * s
        right = (b * c).to(tl.bfloat16).to(tl.float32) + a * s
        if FULL:
            tl.store(O + xo, left)
            tl.store(O + xo + D, right)
        else:
            tl.store(O + xo, left, live)
            tl.store(O + xo + D, right, live)


def ltx2_split_rotary(x, cos, sin):
    """Rotate the two halves of each LTX-2 attention head with per-head tables."""
    if cos.ndim != 4 or cos.shape != sin.shape:
        raise ValueError("cos and sin must have matching [B, H, T, D/2] shapes")
    b, h, t, d = cos.shape
    if not h or not d or x.shape != (b, t, h * 2 * d):
        raise ValueError("x must have shape [B, T, H*D] with positive H and D")
    if x.device.type != "npu" or x.device != cos.device or x.device != sin.device:
        raise ValueError("x, cos and sin must be on the same Ascend NPU")
    if (
        x.dtype != torch.bfloat16
        or cos.dtype != sin.dtype
        or cos.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("expected BF16 x and matching BF16, FP16 or FP32 tables")
    out = x.new_empty(x.shape)
    if not b or not t:
        return out
    bd = min(256, 1 << (d - 1).bit_length())
    bt = min(2048 // bd, 1 << (t - 1).bit_length())
    tiles = b * h * ((t + bt - 1) // bt) * ((d + bd - 1) // bd)
    _rot[(min(40, tiles),)](
        x.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        out,
        (b * h, t, h, d, bt, bd),
        enable_fp_fusion=False,
    )
    return out
