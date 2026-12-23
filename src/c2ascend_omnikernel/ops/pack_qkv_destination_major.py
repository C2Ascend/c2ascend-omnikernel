import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cann.extension import extract_slice, insert_slice
except ImportError as exc:
    raise ImportError(
        "pack_qkv_destination_major requires an Ascend Triton build providing "
        "triton.language.extra.cann.extension.insert_slice and extract_slice"
    ) from exc


@triton.jit
def _base_fast(Q, K, V, O, META: tl.constexpr):
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    D: tl.constexpr = META[2]
    L: tl.constexpr = META[3]
    Q0: tl.constexpr = META[4]
    Q1: tl.constexpr = META[5]
    K0: tl.constexpr = META[6]
    K1: tl.constexpr = META[7]
    V0: tl.constexpr = META[8]
    V1: tl.constexpr = META[9]
    BM: tl.constexpr = META[10]
    if R * H * D > 0:
        BC: tl.constexpr = triton.next_power_of_2(L * D)
        for tile in range(tl.program_id(0), H // L * tl.cdiv(R, BM), META[12]):
            rank = tile // tl.cdiv(R, BM)
            row = tile % tl.cdiv(R, BM) * BM + tl.arange(0, BM)
            col = tl.arange(0, BC)
            head = col // D
            d = col % D
            gh = rank * L + head
            mask = (row[:, None] < R) & (col[None, :] < L * D)
            if Q1 == D:
                qi = row[:, None] * Q0 + rank * L * D + col[None, :]
            else:
                qi = row[:, None] * Q0 + gh[None, :] * Q1 + d[None, :]
            if K1 == D:
                ki = row[:, None] * K0 + rank * L * D + col[None, :]
            else:
                ki = row[:, None] * K0 + gh[None, :] * K1 + d[None, :]
            if V1 == D:
                vi = row[:, None] * V0 + rank * L * D + col[None, :]
            else:
                vi = row[:, None] * V0 + gh[None, :] * V1 + d[None, :]
            dst = (rank * R + row[:, None]) * (L * 3 * D) + head[None, :] * (3 * D) + d[None, :]
            if R % BM == 0 and L * D == BC:
                q = tl.load(Q + qi)
                tl.store(O + dst, q)
                k = tl.load(K + ki)
                tl.store(O + dst + D, k)
                v = tl.load(V + vi)
                tl.store(O + dst + 2 * D, v)
            else:
                q = tl.load(Q + qi, mask)
                tl.store(O + dst, q, mask)
                k = tl.load(K + ki, mask)
                tl.store(O + dst + D, k, mask)
                v = tl.load(V + vi, mask)
                tl.store(O + dst + 2 * D, v, mask)


_POINTERS = ["Q", "K", "V", "O"]


@triton.jit(do_not_specialize=_POINTERS, do_not_specialize_on_alignment=_POINTERS)
def _base_pack(Q, K, V, O, META: tl.constexpr):
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    D: tl.constexpr = META[2]
    L: tl.constexpr = META[3]
    QS0: tl.constexpr = META[4]
    QS1: tl.constexpr = META[5]
    KS0: tl.constexpr = META[6]
    KS1: tl.constexpr = META[7]
    VS0: tl.constexpr = META[8]
    VS1: tl.constexpr = META[9]
    B: tl.constexpr = META[10]
    WIDE: tl.constexpr = META[11]
    RB: tl.constexpr = (R + B - 1) // B
    BD: tl.constexpr = triton.next_power_of_2(D)
    BL: tl.constexpr = triton.next_power_of_2(L)
    for tile in range(tl.program_id(0), H // L * RB, tl.num_programs(0)):
        if WIDE:
            rank = tile.to(tl.int64) // RB
            row = tile.to(tl.int64) % RB * B + tl.arange(0, B)
        else:
            rank = tile // RB
            row = tile % RB * B + tl.arange(0, B)
        h = tl.arange(0, BL)
        d = tl.arange(0, BD)
        if R % B == 0 and L == BL and D == BD:
            mask = None
        else:
            mask = (row[:, None, None] < R) & (h[None, :, None] < L) & (d[None, None, :] < D)
        gh = rank * L + h
        q = tl.load(Q + row[:, None, None] * QS0 + gh[None, :, None] * QS1 + d[None, None, :], mask)
        k = tl.load(K + row[:, None, None] * KS0 + gh[None, :, None] * KS1 + d[None, None, :], mask)
        v = tl.load(V + row[:, None, None] * VS0 + gh[None, :, None] * VS1 + d[None, None, :], mask)
        dst = ((rank * R + row[:, None, None]) * L + h[None, :, None]) * (3 * D) + d[None, None, :]
        tl.store(O + dst, q, mask)
        tl.store(O + dst + D, k, mask)
        tl.store(O + dst + 2 * D, v, mask)


@triton.jit
def _base_copy_output(X, Y, N: tl.constexpr, B: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        x = tile * B + tl.arange(0, B)
        value = tl.load(X + x, x < N)
        tl.store(Y + x, value, x < N)


@triton.jit
def _slice_chunks(Q, K, V, O, META: tl.constexpr):
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    D: tl.constexpr = META[2]
    L: tl.constexpr = META[3]
    BM: tl.constexpr = META[10]
    BC: tl.constexpr = triton.next_power_of_2(L * D)
    N: tl.constexpr = BM * BC
    tl.static_assert(L * D == BC)
    if R * H * D > 0:
        col = tl.arange(0, BC)
        head = col // D
        d = col % D
        lane = tl.arange(0, N)
        for tile in range(
            tl.program_id(0).to(tl.int64)
            if R % BM == 0
            else tl.program_id(0).to(tl.int64) * (H // L * tl.cdiv(R, BM)),
            H // L * tl.cdiv(R, BM),
            tl.num_programs(0) if R % BM == 0 else 1,
        ):
            rank = tile // tl.cdiv(R, BM)
            row_start = tile % tl.cdiv(R, BM) * BM
            row = row_start + tl.arange(0, BM)
            gh = rank * L + head
            qi = row[:, None] * META[4] + gh[None, :] * META[5] + d[None, :]
            ki = row[:, None] * META[6] + gh[None, :] * META[7] + d[None, :]
            vi = row[:, None] * META[8] + gh[None, :] * META[9] + d[None, :]
            if R % BM == 0:
                q = tl.load(Q + qi)
                k = tl.load(K + ki)
                v = tl.load(V + vi)
            else:
                q = tl.load(Q + qi, row[:, None] < R, 0)
                k = tl.load(K + ki, row[:, None] < R, 0)
                v = tl.load(V + vi, row[:, None] < R, 0)
            packed = tl.full((4 * BM * L, D), 0, tl.int32)
            packed = insert_slice(
                packed, q.reshape(BM * L, D), offsets=(0, 0), sizes=(BM * L, D), strides=(3, 1)
            )
            packed = insert_slice(
                packed, k.reshape(BM * L, D), offsets=(1, 0), sizes=(BM * L, D), strides=(3, 1)
            )
            packed = insert_slice(
                packed, v.reshape(BM * L, D), offsets=(2, 0), sizes=(BM * L, D), strides=(3, 1)
            )
            for chunk in tl.static_range(3):
                j = chunk * N + lane
                value = extract_slice(
                    packed.reshape(4 * N), offsets=(chunk * N,), sizes=(N,), strides=(1,)
                )
                dst = (rank * R + row_start) * L * 3 * D + j
                if R % BM == 0:
                    tl.store(O + dst, value)
                else:
                    tl.store(O + dst, value, row_start + j // (3 * L * D) < R)


def _eligible32(q, k, v, world_size):
    if q.dtype != torch.bfloat16:
        return False
    r, h, d = q.shape
    element = q.element_size()
    factor = 8 // element
    if factor <= 1 or r % 64:
        return False
    if not all(
        (
            t.is_contiguous() and d % factor == 0 and (t.storage_offset() % factor == 0)
            for t in (q, k, v)
        )
    ):
        return False
    width = h // world_size * (d // factor)
    return width > 0 and width & width - 1 == 0 and (h // world_size * d <= 512)


def pack_qkv_destination_major(q, k, v, world_size, out):
    """Arrange local heads in contiguous destination-major QKV blocks."""
    shape = q.shape
    if len(shape) != 3 or k.shape != shape or v.shape != shape:
        raise ValueError("q, k and v must have matching 3D shapes")
    rows, heads, size = shape
    if type(world_size) is not int or world_size <= 0 or heads % world_size:
        raise ValueError("world_size must be positive and divide global_heads")
    dtype, device = q.dtype, q.device
    if device.type != "npu" or k.device != device or v.device != device:
        raise ValueError("q, k and v must share one NPU")
    if (
        dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or k.dtype != dtype
        or v.dtype != dtype
    ):
        raise ValueError("q, k and v must share a supported floating point dtype")
    qs, ks, vs = (q.stride(), k.stride(), v.stride())
    if qs[2] != 1 or ks[2] != 1 or vs[2] != 1:
        raise ValueError("q, k, v must have final stride 1")
    local = heads // world_size
    shape = (world_size, rows, local, 3 * size)
    requested = out
    if out is None:
        out = q.new_empty(shape)
    elif (
        out.shape != shape
        or out.dtype != dtype
        or out.device != device
        or (not out.is_contiguous())
    ):
        raise ValueError("out must be contiguous with matching shape, dtype and device")
    if out.numel() == 0:
        return out
    element = q.element_size()
    if requested is not None:
        begin = requested.data_ptr()
        end = begin + 3 * rows * heads * size * element
        for tensor, strides in ((q, qs), (k, ks), (v, vs)):
            ptr = tensor.data_ptr()
            if ptr < end and begin < ptr + element * (
                (rows - 1) * strides[0] + (heads - 1) * strides[1] + size
            ):
                out = q.new_empty(shape)
                break
    nbytes = rows * heads * size * element
    # A single head is a direct three-way copy, even for very long sequences.
    wide_copy = nbytes >= 33554432 and heads > 1
    if wide_copy and _eligible32(q, k, v, world_size) and out.storage_offset() % 2 == 0:
        block = 16 if nbytes >= 134217728 else 8
        programs = max(1, min(80, world_size * ((rows + block - 1) // block)))
        meta = (
            (rows, heads, size // 2, local)
            + tuple((s // 2 for s in qs[:2] + ks[:2] + vs[:2]))
            + (block, 1, 1)
        )
        # A contiguous singleton axis may have a stride unsuitable for a wider dtype.
        _slice_chunks[programs,](
            q.view(-1).view(torch.int32),
            k.view(-1).view(torch.int32),
            v.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            meta,
            num_warps=1,
            multibuffer=False,
        )
    else:
        factor = 8 // element if wide_copy else 1
        strides = qs[:2] + ks[:2] + vs[:2]
        if factor > 1 and (
            size % factor
            or any((s % factor for s in strides))
            or (q.storage_offset() | k.storage_offset() | v.storage_offset() | out.storage_offset())
            % factor
        ):
            factor = 1
        width = size // factor
        if factor > 1:
            q, k, v, target = (
                q.view(torch.int64),
                k.view(torch.int64),
                v.view(torch.int64),
                out.view(-1).view(torch.int64),
            )
            strides = tuple((s // factor for s in strides))
        else:
            target = out
        fast = (
            factor > 1
            and nbytes >= 67108864
            and (rows % 64 == 0)
            and (local * width == 1 << (max(1, local * width) - 1).bit_length())
            and (strides == (heads * width, width) * 3)
        )
        if fast:
            block = max(1, min(64, 8192 // max(1, 1 << (max(1, local * width) - 1).bit_length())))
            programs = max(1, min(80, world_size * ((rows + block - 1) // block)))
            meta = (rows, heads, width, local) + strides + (block, 1, programs)
            _base_fast[programs,](q, k, v, target, meta, num_warps=1, multibuffer=False)
        else:
            padded_heads = 1 << (local - 1).bit_length()
            padded_width = 1 << (width - 1).bit_length()
            block = max(1, min(32, 4096 // (padded_heads * padded_width)))
            tiles = world_size * ((rows + block - 1) // block)
            # A strided input can need wider addressing even when the output is small.
            bound = (rows - 1) * max(strides[::2]) + (heads - 1) * max(strides[1::2]) + width
            wide = max(bound, 3 * rows * heads * width) >= 2**31
            meta = (rows, heads, width, local) + strides + (block, wide)
            _base_pack.run(q, k, v, target, meta, grid=(min(40, tiles),), warmup=False)
    if requested is not None and out is not requested:
        total = 3 * rows * heads * size
        _base_copy_output[max(1, min(80, (total + 1024 - 1) // 1024)),](out, requested, total, 1024)
        return requested
    return out
