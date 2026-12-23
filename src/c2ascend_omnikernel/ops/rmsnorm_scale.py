import math

import torch
import triton
import triton.language as tl


@triton.jit
def _offset(row, SH: tl.constexpr, ST: tl.constexpr):
    base = tl.full((), 0, tl.int64)
    for j in tl.static_range(len(SH) - 1, -1, -1):
        base += (row % SH[j]).to(tl.int64) * ST[j]
        row //= SH[j]
    return base


@triton.jit
def _row(
    X,
    W,
    S,
    Y,
    M: tl.constexpr,
    D: tl.constexpr,
    REP: tl.constexpr,
    XSH: tl.constexpr,
    XST: tl.constexpr,
    SSH: tl.constexpr,
    SST: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
):
    c = tl.arange(0, B)
    for row in tl.range(tl.program_id(0), M, tl.num_programs(0), num_stages=1):
        x = tl.load(X + _offset(row, XSH, XST) + c * XST[-1], c < D, other=0).to(tl.float32)
        w = tl.load(W + c, c < D, other=0).to(tl.float32)
        s = tl.load(S + _offset(row // REP, SSH, SST) + c * SST[-1], c < D, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        n = (x * inv).to(tl.bfloat16).to(tl.float32)
        z = (n * w).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + row * D + c, z * s, c < D)


@triton.jit
def _lean(X, W, S, Y, P: tl.constexpr):
    M: tl.constexpr = P[0]
    D: tl.constexpr = P[1]
    REP: tl.constexpr = P[2]
    EPS: tl.constexpr = P[3]
    B: tl.constexpr = P[4]
    col = tl.arange(0, B)
    for row in tl.range(tl.program_id(0), M, tl.num_programs(0), num_stages=1):
        x = tl.load(X + row * D + col, col < D, other=0).to(tl.float32)
        w = tl.load(W + col, col < D, other=0).to(tl.float32)
        s = tl.load(S + row // REP * D + col, col < D, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        n = (x * inv).to(tl.bfloat16).to(tl.float32)
        z = (n * w).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + row * D + col, z * s, col < D)


def _flat_rows(t):
    if t.ndim <= 2:
        return True
    row_stride = None
    rows = 1
    for size, stride in zip(reversed(t.shape[:-1]), reversed(t.stride()[:-1])):
        if size == 1:
            continue
        if row_stride is None:
            row_stride = stride
        elif stride != row_stride * rows:
            return False
        rows *= size
    return True


@triton.jit
def _wide_partials(
    X, P, M: tl.constexpr, D: tl.constexpr, XSH: tl.constexpr, XST: tl.constexpr, B: tl.constexpr
):
    c = tl.arange(0, B)
    TILES: tl.constexpr = (D + B - 1) // B
    for block in tl.range(tl.program_id(0), M * TILES, tl.num_programs(0), num_stages=1):
        row = block // TILES
        col = block % TILES * B + c
        x = tl.load(X + _offset(row, XSH, XST) + col * XST[-1], col < D, other=0).to(tl.float32)
        tl.store(P + block, tl.sum(x * x, 0))


@triton.jit
def _wide_finish(
    X,
    W,
    S,
    P,
    Y,
    M: tl.constexpr,
    D: tl.constexpr,
    REP: tl.constexpr,
    XSH: tl.constexpr,
    XST: tl.constexpr,
    SSH: tl.constexpr,
    SST: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
    BT: tl.constexpr,
):
    c = tl.arange(0, B)
    t = tl.arange(0, BT)
    TILES: tl.constexpr = (D + B - 1) // B
    for block in tl.range(tl.program_id(0), M * TILES, tl.num_programs(0), num_stages=1):
        row = block // TILES
        col = block % TILES * B + c
        partials = tl.load(P + row * TILES + t, t < TILES, other=0)
        inv = tl.rsqrt(tl.sum(partials, 0) / D + EPS)
        x = tl.load(X + _offset(row, XSH, XST) + col * XST[-1], col < D, other=0).to(tl.float32)
        w = tl.load(W + col, col < D, other=0).to(tl.float32)
        s = tl.load(S + _offset(row // REP, SSH, SST) + col * SST[-1], col < D, other=0).to(
            tl.float32
        )
        n = (x * inv).to(tl.bfloat16).to(tl.float32)
        z = (n * w).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + row * D + col, z * s, col < D)


@triton.jit(do_not_specialize=["X", "W", "S", "Y"])
def _bf_small(X, W, S, Y, P: tl.constexpr):
    M: tl.constexpr = P[0]
    D: tl.constexpr = P[1]
    REP: tl.constexpr = P[2]
    EPS: tl.constexpr = P[3]
    B: tl.constexpr = P[4]
    col = tl.arange(0, B)
    for row in tl.range(tl.program_id(0), M, tl.num_programs(0), num_stages=1):
        x = tl.load(X + row * D + col, col < D, other=0).to(tl.float32)
        w = tl.load(W + col, col < D, other=0)
        s = tl.load(S + row // REP * D + col, col < D, other=0)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        n = (x * inv).to(tl.bfloat16)
        z = (n * w).to(tl.bfloat16)
        tl.store(Y + row * D + col, z * s, col < D)


@triton.jit(do_not_specialize=["X", "W", "S", "Y"])
def _delayed_tile_compact(X, W, S, Y, P: tl.constexpr):
    M: tl.constexpr = P[0]
    D: tl.constexpr = P[1]
    REP: tl.constexpr = P[2]
    EPS: tl.constexpr = P[3]
    R: tl.constexpr = P[4]
    c = tl.arange(0, D)
    r = tl.arange(0, R)
    for block in tl.range(tl.program_id(0), M // R, tl.num_programs(0), num_stages=1):
        row = block * R + r
        x = tl.load(X + row[:, None] * D + c[None, :]).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        n = (x * inv[:, None]).to(tl.bfloat16)
        w = tl.load(W + c)
        z = (n * w[None, :]).to(tl.bfloat16)
        s = tl.load(S + row[:, None] // REP * D + c[None, :])
        tl.store(Y + row[:, None] * D + c[None, :], z * s)


@triton.jit(do_not_specialize=["X", "W", "S", "Y"])
def _bf_tile_compact(X, W, S, Y, P: tl.constexpr):
    M: tl.constexpr = P[0]
    D: tl.constexpr = P[1]
    REP: tl.constexpr = P[2]
    EPS: tl.constexpr = P[3]
    B: tl.constexpr = P[4]
    R: tl.constexpr = P[5]
    CONT: tl.constexpr = P[6]
    c = tl.arange(0, B)
    r = tl.arange(0, R)
    w = tl.load(W + c, c < D, other=0)
    for block in tl.range(tl.program_id(0), tl.cdiv(M, R), tl.num_programs(0), num_stages=1):
        row = block * R + r
        if CONT:
            x = tl.load(X + row[:, None] * D + c[None, :]).to(tl.float32)
            if REP == 1:
                s = tl.load(S + row[:, None] * D + c[None, :])
            else:
                s = tl.load(S + row[:, None] // REP * D + c[None, :])
        else:
            x = tl.load(
                X + row[:, None] * D + c[None, :], (row[:, None] < M) & (c[None, :] < D), other=0
            ).to(tl.float32)
            s = tl.load(
                S + row[:, None] // REP * D + c[None, :],
                (row[:, None] < M) & (c[None, :] < D),
                other=0,
            )
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        n = (x * inv[:, None]).to(tl.bfloat16)
        z = (n * w[None, :]).to(tl.bfloat16)
        if CONT:
            tl.store(Y + row[:, None] * D + c[None, :], z * s)
        else:
            tl.store(
                Y + row[:, None] * D + c[None, :], z * s, (row[:, None] < M) & (c[None, :] < D)
            )


@triton.jit(do_not_specialize=["X", "W", "S", "Y"])
def _small_exact3_compact(X, W, S, Y, P: tl.constexpr):
    M: tl.constexpr = P[0]
    D: tl.constexpr = P[1]
    REP: tl.constexpr = P[2]
    EPS: tl.constexpr = P[3]
    R: tl.constexpr = P[4]
    c = tl.arange(0, D // 3)
    r = tl.arange(0, R)
    for block in tl.range(tl.program_id(0), M // R, tl.num_programs(0), num_stages=1):
        row = block * R + r
        c0 = c + 0 * (D // 3)
        x0 = tl.load(X + row[:, None] * D + c0[None, :]).to(tl.float32)
        c1 = c + 1 * (D // 3)
        x1 = tl.load(X + row[:, None] * D + c1[None, :]).to(tl.float32)
        c2 = c + 2 * (D // 3)
        x2 = tl.load(X + row[:, None] * D + c2[None, :]).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1 + x2 * x2, 1) / D + EPS)
        n0 = (x0 * inv[:, None]).to(tl.bfloat16)
        w0 = tl.load(W + c0)
        z0 = (n0 * w0[None, :]).to(tl.bfloat16)
        s0 = tl.load(S + row[:, None] // REP * D + c0[None, :])
        tl.store(Y + row[:, None] * D + c0[None, :], z0 * s0)
        n1 = (x1 * inv[:, None]).to(tl.bfloat16)
        w1 = tl.load(W + c1)
        z1 = (n1 * w1[None, :]).to(tl.bfloat16)
        s1 = tl.load(S + row[:, None] // REP * D + c1[None, :])
        tl.store(Y + row[:, None] * D + c1[None, :], z1 * s1)
        n2 = (x2 * inv[:, None]).to(tl.bfloat16)
        w2 = tl.load(W + c2)
        z2 = (n2 * w2[None, :]).to(tl.bfloat16)
        s2 = tl.load(S + row[:, None] // REP * D + c2[None, :])
        tl.store(Y + row[:, None] * D + c2[None, :], z2 * s2)


@triton.jit
def _tile(X, W, S, Y, PARAMS: tl.constexpr):
    M: tl.constexpr = PARAMS[0]
    D: tl.constexpr = PARAMS[1]
    REP: tl.constexpr = PARAMS[2]
    EPS: tl.constexpr = PARAMS[3]
    B: tl.constexpr = PARAMS[4]
    R: tl.constexpr = PARAMS[5]
    CONT: tl.constexpr = PARAMS[6]
    c = tl.arange(0, B)
    r = tl.arange(0, R)
    w = tl.load(W + c, c < D, other=0).to(tl.float32)
    for block in tl.range(tl.program_id(0), tl.cdiv(M, R), tl.num_programs(0), num_stages=1):
        row = block * R + r
        if CONT:
            x = tl.load(X + row[:, None] * D + c[None, :]).to(tl.float32)
            if REP == 1:
                s = tl.load(S + row[:, None] * D + c[None, :]).to(tl.float32)
            else:
                s = tl.load(S + row[:, None] // REP * D + c[None, :]).to(tl.float32)
        else:
            x = tl.load(
                X + row[:, None] * D + c[None, :], (row[:, None] < M) & (c[None, :] < D), other=0
            ).to(tl.float32)
            s = tl.load(
                S + row[:, None] // REP * D + c[None, :],
                (row[:, None] < M) & (c[None, :] < D),
                other=0,
            ).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        n = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        z = (n * w[None, :]).to(tl.bfloat16).to(tl.float32)
        if CONT:
            tl.store(Y + row[:, None] * D + c[None, :], z * s)
        else:
            tl.store(
                Y + row[:, None] * D + c[None, :], z * s, (row[:, None] < M) & (c[None, :] < D)
            )


@triton.jit
def _delayed_tile(X, W, S, Y, PARAMS: tl.constexpr):
    M: tl.constexpr = PARAMS[0]
    D: tl.constexpr = PARAMS[1]
    REP: tl.constexpr = PARAMS[2]
    EPS: tl.constexpr = PARAMS[3]
    R: tl.constexpr = PARAMS[4]
    c = tl.arange(0, D)
    r = tl.arange(0, R)
    for block in tl.range(tl.program_id(0), M // R, tl.num_programs(0), num_stages=1):
        row = block * R + r
        x = tl.load(X + row[:, None] * D + c[None, :]).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        n = (x * inv[:, None]).to(tl.bfloat16)
        w = tl.load(W + c)
        z = (n * w[None, :]).to(tl.bfloat16)
        s = tl.load(S + row[:, None] // REP * D + c[None, :])
        tl.store(Y + row[:, None] * D + c[None, :], z * s)


def _dense_plan(m, d, repeat, eps, block):
    # Return the kernel, its packed compile-time constants, and the 1D grid size.
    params = (m, d, repeat, eps)
    if 32 <= m < 1024 and m % 4 == 0 and d in (1536, 2048, 4096):
        rows = 2 if m < 64 or d == 4096 else 4
        programs = min(m // rows, 40)
        if d == 1536:
            if m >= 64:
                return _small_exact3_compact, (*params, rows), programs
            return _bf_tile_compact, (*params, block, rows, False), programs
        return _delayed_tile_compact, (*params, rows), programs
    if 1024 <= m < 8192 and d in (2048, 4096):
        rows = 4 if d == 2048 else 2
        if m % rows == 0:
            return _delayed_tile, (*params, rows), min(m // rows, 40)
    if m >= 8192:
        rows = 4 if d <= 2048 else 2
        complete = m % rows == 0 and d == block
        programs = min(triton.cdiv(m, rows), 40 if rows == 4 else 80)
        return _tile, (*params, block, rows, complete), programs
    return _bf_small if m < 1024 else _lean, (*params, block), min(m, 40)


def _wide(x, weight, scale, y, m, d, repeat, eps, options):
    tiles = triton.cdiv(d, 512)
    partials = torch.empty((m * tiles,), dtype=torch.float32, device=x.device)
    grid = (min(m * tiles, 40),)
    x_layout = (tuple(x.shape[:-1]), tuple(x.stride()))
    _wide_partials.run(x, partials, m, d, *x_layout, 512, grid=grid, **options)
    _wide_finish.run(
        x,
        weight,
        scale,
        partials,
        y,
        m,
        d,
        repeat,
        *x_layout,
        tuple(scale.shape[:-1]),
        tuple(scale.stride()),
        eps,
        512,
        triton.next_power_of_2(tiles),
        grid=grid,
        **options,
    )


def rmsnorm_scale(x, weight, scale, eps):
    """Scale consecutive groups of BF16 rows, returning None outside the supported layout."""
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not x.ndim or not scale.ndim:
        return None
    if not x.dtype == weight.dtype == scale.dtype == torch.bfloat16:
        return None
    if x.device.type != "npu" or not x.device == weight.device == scale.device:
        return None
    d = x.shape[-1]
    if (
        not 0 < d <= 8192
        or weight.shape != (d,)
        or not weight.is_contiguous()
        or scale.shape[-1] != d
    ):
        return None
    m, groups = x.numel() // d, scale.numel() // d
    if not groups or m % groups or not _flat_rows(x) or not _flat_rows(scale):
        return None
    y = x.new_empty(x.shape)
    if not m:
        return y
    repeat = m // groups
    block = max(64, triton.next_power_of_2(d))
    options = dict(warmup=False, num_warps=4, num_stages=1, enable_fp_fusion=False)
    if d > 4096:
        _wide(x, weight, scale, y, m, d, repeat, float(eps), options)
    elif x.is_contiguous() and scale.is_contiguous():
        kernel, params, programs = _dense_plan(m, d, repeat, float(eps), block)
        kernel.run(x, weight, scale, y, params, grid=(programs,), **options)
    else:
        _row.run(
            x,
            weight,
            scale,
            y,
            m,
            d,
            repeat,
            tuple(x.shape[:-1]),
            tuple(x.stride()),
            tuple(scale.shape[:-1]),
            tuple(scale.stride()),
            float(eps),
            block,
            grid=(min(m, 40),),
            **options,
        )
    return y
