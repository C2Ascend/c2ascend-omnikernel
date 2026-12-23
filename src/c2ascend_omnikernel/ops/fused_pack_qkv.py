import torch
import triton
import triton.language as tl


_POINTERS = ["Q", "K", "V", "I", "O", "ERR"]
_INDEX_ERROR = "indices must be in [0, B*S)"


@triton.jit(do_not_specialize=_POINTERS, do_not_specialize_on_alignment=_POINTERS)
def _pack_kernel(Q, K, V, I, O, ERR, META: tl.constexpr):
    N: tl.constexpr = META[0]
    LIMIT: tl.constexpr = META[1]
    WIDTH: tl.constexpr = META[2]
    STRIDE: tl.constexpr = META[3]
    BLOCK: tl.constexpr = META[4]
    WIDE: tl.constexpr = META[5]
    GROUP: tl.constexpr = META[6]
    PLANE: tl.constexpr = N * WIDTH
    pid = tl.program_id(0)
    bad = tl.full((), 0, tl.int32)
    for base in range(pid * GROUP, N, tl.num_programs(0) * GROUP):
        row = base + tl.arange(0, GROUP)
        if WIDE:
            offset = row.to(tl.int64) * STRIDE
        else:
            offset = row * STRIDE
        index = tl.load(I + offset, row < N, 0)
        # Check the original integer width. Row zero is valid for padded lanes.
        live = (index >= 0) & (index < LIMIT)
        bad = bad | tl.max((live == 0).to(tl.int32), 0)
        safe = tl.where(live, index, 0)
        if WIDE:
            src = safe.to(tl.int64) * WIDTH
            dst = row.to(tl.int64) * WIDTH
        else:
            src = safe.to(tl.int32) * WIDTH
            dst = row * WIDTH
        for start in range(0, WIDTH, BLOCK):
            col = start + tl.arange(0, BLOCK)
            if WIDTH % BLOCK == 0 and N % GROUP == 0:
                mask = None
            else:
                mask = (row < N)[:, None] & (col < WIDTH)[None, :]
            source = src[:, None] + col[None, :]
            dest = dst[:, None] + col[None, :]
            a = tl.load(Q + source, mask)
            b = tl.load(K + source, mask)
            c = tl.load(V + source, mask)
            tl.store(O + dest, a, mask)
            tl.store(O + PLANE + dest, b, mask)
            tl.store(O + 2 * PLANE + dest, c, mask)
    tl.store(ERR + pid, bad)


def fused_pack_qkv(q, k, v, indices):
    """Gather the same flattened token positions from padded Q, K and V."""
    shape = q.shape
    if len(shape) != 4 or k.shape != shape or v.shape != shape:
        raise ValueError("q, k and v must share shape [B, S, H, D]")
    device = q.device
    if device.type != "npu" or not device == k.device == v.device == indices.device:
        raise ValueError("q, k, v and indices must share one NPU")
    if (
        q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not q.dtype == k.dtype == v.dtype
    ):
        raise ValueError("q, k and v must share a supported floating point dtype")
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be a vector of int32 or int64")
    b, s, h, d = shape
    n = indices.numel()
    width, limit = h * d, b * s
    if n and not limit:
        raise ValueError(_INDEX_ERROR)
    out = q.new_empty((3, n, h, d))
    if not n or not width:
        if n and ((indices < 0) | (indices >= limit)).any().item():
            raise ValueError(_INDEX_ERROR)
        return out.unbind(0)
    stride = indices.stride(0)
    block = min(2048, 1 << (width - 1).bit_length())
    group = min(16, 4096 // block)
    wide = max(width * max(limit, 3 * (n + group)), (n + group) * stride) >= 2**31
    programs = min(40, (n + group - 1) // group)
    errors = indices.new_empty((programs,))
    _pack_kernel.run(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        indices,
        out,
        errors,
        (n, limit, width, stride, block, wide, group),
        grid=(programs,),
        warmup=False,
    )
    # Make the three views while the device finishes the copy. State is local to this call.
    result = out.unbind(0)
    if any(errors.tolist()):
        raise ValueError(_INDEX_ERROR)
    return result
