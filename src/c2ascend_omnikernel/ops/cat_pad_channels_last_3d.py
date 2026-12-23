import torch
import triton as tr
import triton.language as tl


@tr.jit
def _rows(X, CX, Y, Z, G: tl.constexpr, BLOCK: tl.constexpr, BLOCKZ: tl.constexpr):
    B: tl.constexpr = G[0]
    TC: tl.constexpr = G[1]
    T: tl.constexpr = G[2]
    H: tl.constexpr = G[3]
    OT: tl.constexpr = G[4]
    OH: tl.constexpr = G[5]
    FRONT: tl.constexpr = G[6]
    HT: tl.constexpr = G[7]
    RW: tl.constexpr = G[8]
    SW: tl.constexpr = G[9]
    WLC: tl.constexpr = G[10]
    NCH: tl.constexpr = G[11]
    K: tl.constexpr = G[12]
    KH: tl.constexpr = G[13]
    KWC: tl.constexpr = G[14]
    NCHZ: tl.constexpr = G[15]
    ZN0: tl.constexpr = G[16]
    ZF0: tl.constexpr = G[17]
    ZN1: tl.constexpr = G[18]
    ZF1: tl.constexpr = G[19]
    ZN2: tl.constexpr = G[20]
    ZF2: tl.constexpr = G[21]
    P0 = tl.program_id(0)
    NP = tl.num_programs(0)
    if FRONT > 0:
        for p in range(P0, B * FRONT * OH * NCH, NP):
            row = p // NCH
            i = p % NCH * BLOCK + tl.arange(0, BLOCK)
            h = row % OH
            fr = row // OH
            tt = fr % FRONT
            bb = fr // FRONT
            v = tl.zeros([BLOCK], dtype=Y.dtype.element_ty)

            tl.store(Y + ((bb * OT + tt + (0)) * OH + h) * RW + i, v, i < RW)
    if ZN0 > 0:
        for q in range(P0, B * ZN0 * KH * NCHZ, NP):
            zrow = q // NCHZ
            ii = q % NCHZ * BLOCKZ + tl.arange(0, BLOCKZ)
            hh = zrow % KH
            zfr = zrow // KH
            zt = zfr % ZN0
            bz = zfr // ZN0
            u = tl.zeros([BLOCKZ], dtype=Y.dtype.element_ty)
            tl.store(Z + ((bz * K + zt + ZF0 - OT + K) * KH + hh) * KWC + ii, u, ii < KWC)
    if TC > 0:
        for p in range(P0, B * TC * OH * NCH, NP):
            row = p // NCH
            i = p % NCH * BLOCK + tl.arange(0, BLOCK)
            h = row % OH
            fr = row // OH
            tt = fr % TC
            bb = fr // TC
            sh = h - HT
            j = i - WLC
            v = tl.load(
                CX + ((bb * TC + tt) * H + sh) * SW + j,
                (i < RW) & (j >= 0) & (j < SW) & (sh >= 0) & (sh < H),
                other=0,
            )

            tl.store(Y + ((bb * OT + tt + (FRONT)) * OH + h) * RW + i, v, i < RW)
    if ZN1 > 0:
        for q in range(P0, B * ZN1 * KH * NCHZ, NP):
            zrow = q // NCHZ
            ii = q % NCHZ * BLOCKZ + tl.arange(0, BLOCKZ)
            hh = zrow % KH
            zfr = zrow // KH
            zt = zfr % ZN1
            bz = zfr // ZN1
            u = tl.load(CX + ((bz * TC + zt + ZF1 - FRONT) * H + hh) * SW + ii, ii < KWC, other=0)
            tl.store(Z + ((bz * K + zt + (ZF1) - OT + K) * KH + hh) * KWC + ii, u, ii < KWC)
    if T > 0:
        for p in range(P0, B * T * OH * NCH, NP):
            row = p // NCH
            i = p % NCH * BLOCK + tl.arange(0, BLOCK)
            h = row % OH
            fr = row // OH
            tt = fr % T
            bb = fr // T
            sh = h - HT
            j = i - WLC
            v = tl.load(
                X + ((bb * T + tt) * H + sh) * SW + j,
                (i < RW) & (j >= 0) & (j < SW) & (sh >= 0) & (sh < H),
                other=0,
            )

            tl.store(Y + ((bb * OT + tt + (FRONT + TC)) * OH + h) * RW + i, v, i < RW)
    if ZN2 > 0:
        for q in range(P0, B * ZN2 * KH * NCHZ, NP):
            zrow = q // NCHZ
            ii = q % NCHZ * BLOCKZ + tl.arange(0, BLOCKZ)
            hh = zrow % KH
            zfr = zrow // KH
            zt = zfr % ZN2
            bz = zfr // ZN2
            u = tl.load(
                X + ((bz * T + zt + ZF2 - FRONT - TC) * H + hh) * SW + ii, ii < KWC, other=0
            )
            tl.store(Z + ((bz * K + zt + (ZF2) - OT + K) * KH + hh) * KWC + ii, u, ii < KWC)


@tr.jit
def _general(X, CX, Y, Z, G: tl.constexpr, XS: tl.constexpr, CS: tl.constexpr, BLOCK: tl.constexpr):
    TC: tl.constexpr = G[0]
    T: tl.constexpr = G[1]
    H: tl.constexpr = G[2]
    W: tl.constexpr = G[3]
    C: tl.constexpr = G[4]
    OT: tl.constexpr = G[5]
    OH: tl.constexpr = G[6]
    OW: tl.constexpr = G[7]
    FRONT: tl.constexpr = G[8]
    HT: tl.constexpr = G[9]
    WL: tl.constexpr = G[10]
    N: tl.constexpr = G[11]
    K: tl.constexpr = G[12]
    KH: tl.constexpr = G[13]
    KW: tl.constexpr = G[14]
    H0: tl.constexpr = G[15]
    W0: tl.constexpr = G[16]
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = i % C
    w = i // C % OW
    h = i // (C * OW) % OH
    f = i // (C * OW * OH)
    t = f % OT
    b = f // OT
    sh = h - HT
    sw = w - WL
    st = t - FRONT
    keep = i < N
    inner = keep & (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H)
    v = tl.load(
        X + b * XS[0] + c * XS[1] + (st - TC) * XS[2] + sh * XS[3] + sw * XS[4],
        inner & (st >= TC) & (st < TC + T),
        other=0,
    ).to(Y.dtype.element_ty)
    if TC > 0:
        u = tl.load(
            CX + b * CS[0] + c * CS[1] + st * CS[2] + sh * CS[3] + sw * CS[4],
            inner & (st >= 0) & (st < TC),
            other=0,
        ).to(Y.dtype.element_ty)
        v = tl.where(st < TC, u, v)
    tl.store(Y + i, v, keep)
    if K > 0:
        ch = h - H0
        cw = w - W0
        tl.store(
            Z + ((((b * K + t - OT + K) * KH + ch) * KW + cw) * C + c),
            v,
            keep & (ch >= 0) & (ch < KH) & (cw >= 0) & (cw < KW) & (t >= OT - K),
        )


def _check_args(x, cache_x, padding, keep_cache_t):
    if x.ndim != 5 or x.device.type != "npu":
        raise ValueError("x must be a 5D NPU tensor")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("expected float16, bfloat16 or float32")
    if cache_x is not None:
        if (
            cache_x.ndim != 5
            or cache_x.shape[:2] != x.shape[:2]
            or cache_x.shape[3:] != x.shape[3:]
        ):
            raise ValueError("x and cache_x may differ in temporal length only")
        if cache_x.device != x.device or cache_x.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("cache_x must be a supported floating point tensor on the same NPU")
    if len(padding) != 6 or any(type(p) is not int or p < 0 for p in padding):
        raise ValueError("padding must contain six nonnegative integers")
    if type(keep_cache_t) is not int:
        raise ValueError("keep_cache_t must be an integer")


def _cache_spans(front, tc, t, k):
    """Length and starting frame of each segment intersecting the last k frames."""
    start = front + tc + t - k
    spans = []
    first = 0
    for length in (front, tc, t):
        offset = max(first, start)
        first += length
        spans.extend((max(first - offset, 0), offset))
    return tuple(spans)


def _launch_rows(x, cx, out, z, tc, front, ht, wl, k):
    b, c, t, h, w = x.shape
    ot, oh, ow = out.shape[2:]
    rw = ow * c
    block = min(2048, tr.next_power_of_2(rw))
    nch = tr.cdiv(rw, block)
    kwc = w * c if k else 0
    blockz = min(2048, 1 << kwc.bit_length())
    nchz = tr.cdiv(kwc, blockz)
    work = max(b * ot * oh * nch, b * k * h * nchz)
    meta = (
        b,
        tc,
        t,
        h,
        ot,
        oh,
        front,
        ht,
        rw,
        w * c,
        wl * c,
        nch,
        k,
        h,
        kwc,
        nchz,
        *_cache_spans(front, tc, t, k),
    )
    _rows[(min(work, 40),)](x, cx, out, z, meta, block, blockz)


def _output(shape, dtype, device):
    _, c, t, h, w = shape
    strides = (t * h * w * c, 1, h * w * c, w * c, c)
    return torch.empty_strided(shape, strides, dtype=dtype, device=device)


def cat_pad_channels_last_3d(x, cache_x, padding, keep_cache_t):
    """Prepare a channels-last 3D input and optionally the next compact cache."""
    _check_args(x, cache_x, padding, keep_cache_t)
    wl, wr, ht, hb, tf, tb = padding
    if wl != wr or ht != hb or tb != 0:
        return None
    b, c, t, h, w = x.shape
    tc = 0 if cache_x is None else cache_x.size(2)
    cx = x if cache_x is None else cache_x
    front = max(tf - tc, 0)
    ot, oh, ow = tc + t + front, h + ht + hb, w + wl + wr
    k = max(0, min(keep_cache_t, ot))
    dtype = torch.promote_types(x.dtype, cx.dtype)
    out = _output((b, c, ot, oh, ow), dtype, x.device)
    z = out
    if keep_cache_t > 0:
        z = _output((b, c, k, h, w), dtype, x.device)

    if out.numel():
        packed = x.is_contiguous(memory_format=torch.channels_last_3d)
        if (
            packed
            and cx.dtype == x.dtype
            and cx.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            _launch_rows(x, cx, out, z, tc, front, ht, wl, k if z.numel() else 0)
        else:
            n = out.numel()
            meta = (tc, t, h, w, c, ot, oh, ow, front, ht, wl, n, k, h, w, ht, wl)
            _general[(tr.cdiv(n, 1024),)](x, cx, out, z, meta, x.stride(), cx.stride(), 1024)
    return (out, z) if keep_cache_t > 0 else out
