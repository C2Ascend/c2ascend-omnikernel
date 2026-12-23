import torch
import triton
import triton.language as tl


_POINTERS = ["X", "SH", "SC", "I", "O", "ERR"]
_INDEX_ERROR = "index outside the scale and shift tables"


@triton.jit(do_not_specialize=_POINTERS, do_not_specialize_on_alignment=_POINTERS)
def _kernel(X, SH, SC, I, O, ERR, META: tl.constexpr):
    R: tl.constexpr = META[0]
    H: tl.constexpr = META[1]
    V: tl.constexpr = META[2]
    IS: tl.constexpr = META[3]
    X0: tl.constexpr = META[4]
    X1: tl.constexpr = META[5]
    SH0: tl.constexpr = META[6]
    SH1: tl.constexpr = META[7]
    SC0: tl.constexpr = META[8]
    SC1: tl.constexpr = META[9]
    BC: tl.constexpr = META[10]
    NC: tl.constexpr = (H + BC - 1) // BC
    pid = tl.program_id(0)
    bad = tl.full((), 0, tl.int32)
    for p in range(pid, R * NC, tl.num_programs(0)):
        row = p // NC
        col = p % NC * BC + tl.arange(0, BC)
        index = tl.load(I + row * IS)
        # Reject out-of-range INT64 values before narrowing to the checked offset width.
        live = (index >= -V) & (index < V)
        bad = bad | (live == 0).to(tl.int32)
        safe = tl.where(live, index, 0).to(tl.int32)
        idx = tl.where(safe < 0, safe + V, safe)
        if H % BC == 0:
            x = tl.load(X + row * X0 + col * X1).to(tl.float32)
            sh = tl.load(SH + idx * SH0 + col * SH1).to(tl.float32)
            sc = tl.load(SC + idx * SC0 + col * SC1).to(tl.float32)
        else:
            x = tl.load(X + row * X0 + col * X1, col < H, 0).to(tl.float32)
            sh = tl.load(SH + idx * SH0 + col * SH1, col < H, 0).to(tl.float32)
            sc = tl.load(SC + idx * SC0 + col * SC1, col < H, 0).to(tl.float32)
        factor = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
        product = (x * factor).to(tl.bfloat16).to(tl.float32)
        if H % BC == 0:
            tl.store(O + row * H + col, product + sh)
        else:
            tl.store(O + row * H + col, product + sh, col < H)
    tl.store(ERR + pid, bad)


def _max_offset(tensor):
    return sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))


def indexed_scale_shift(x, shift, scale, indices):
    """Apply per-row BF16 AdaLN parameters selected by signed indices."""
    if x.ndim != 2 or scale.ndim != 2 or shift.shape != scale.shape:
        raise ValueError("expected a matrix and matching scale and shift tables")
    rows, hidden = x.shape
    if scale.shape[1] != hidden or indices.shape != (rows,):
        raise ValueError("expected one index per row and matching hidden dimensions")
    if x.device.type != "npu" or any(t.device != x.device for t in (shift, scale, indices)):
        raise ValueError("all inputs must be on the same Ascend NPU")
    if any(t.dtype != torch.bfloat16 for t in (x, shift, scale)):
        raise ValueError("x, shift and scale must be BF16")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be int32 or int64")
    variants = scale.shape[0]
    if max(rows * hidden, variants, *map(_max_offset, (x, scale, shift, indices))) > 2**31 - 1:
        raise ValueError("tensor offsets must fit in signed 32-bit integers")
    if rows and not variants:
        raise IndexError(_INDEX_ERROR)
    out = x.new_empty((rows, hidden))
    if not rows or not hidden:
        if rows and ((indices < -variants) | (indices >= variants)).any().item():
            raise IndexError(_INDEX_ERROR)
        return out
    bc = min(1024, 1 << (hidden - 1).bit_length())
    programs = min(40, rows * ((hidden + bc - 1) // bc))
    errors = indices.new_empty((programs,), dtype=torch.int32)
    strides = (indices.stride(0), *x.stride(), *shift.stride(), *scale.stride())
    meta = (rows, hidden, variants, *strides, bc)
    _kernel[(programs,)](x, shift, scale, indices, out, errors, meta, enable_fp_fusion=False)
    if any(errors.tolist()):
        raise IndexError(_INDEX_ERROR)
    return out
