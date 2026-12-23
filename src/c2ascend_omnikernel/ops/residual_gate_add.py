import torch
import triton
import triton.language as tl

BLOCK_CANDIDATES = (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
NUM_PROGRAMS = 40


@triton.jit
def _round(v, BF16: tl.constexpr, DT: tl.constexpr):
    if BF16:
        b = v.to(tl.int32, bitcast=True)
        return ((b + 32767 + ((b >> 16) & 1)) & -65536).to(tl.float32, bitcast=True)
    return v.to(DT).to(tl.float32)


@triton.jit
def _flat(R, U, G, O, NTASK, BF16: tl.constexpr, BD: tl.constexpr, NP: tl.constexpr):
    cols = tl.arange(0, BD)
    for task in tl.range(tl.program_id(0), NTASK, NP):
        off = task * BD + cols
        r = tl.load(R + off).to(tl.float32)
        u = tl.load(U + off).to(tl.float32)
        g = tl.load(G + off).to(tl.float32)
        tl.store(O + off, r + _round(u * g, BF16, O.dtype.element_ty))


@triton.jit
def _rows(
    R,
    U,
    G,
    O,
    M,
    D: tl.constexpr,
    CB: tl.constexpr,
    BF16: tl.constexpr,
    BD: tl.constexpr,
    NP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BD)
    for cb in tl.range(0, CB):
        col = cb * BD + cols
        g = tl.load(G + col).to(tl.float32)
        for row in tl.range(pid, M, NP):
            off = row * D + col
            r = tl.load(R + off).to(tl.float32)
            u = tl.load(U + off).to(tl.float32)
            tl.store(O + off, r + _round(u * g, BF16, O.dtype.element_ty))


def _block(d):
    for size in BLOCK_CANDIDATES:
        if d % size == 0:
            return size
    return 1


def residual_gate_add(residual, update, gate):
    """Add an elementwise or row-broadcast gated update with an intermediate round."""
    if residual.ndim < 2 or residual.shape != update.shape:
        raise ValueError("residual and update must have matching shapes and rank >= 2")
    row_shape = (1,) * (residual.ndim - 1) + (residual.shape[-1],)
    if gate.shape not in (residual.shape, row_shape):
        raise ValueError("gate must match residual or be a single broadcast row")
    if residual.device.type != "npu" or not residual.device == update.device == gate.device:
        raise ValueError("all inputs must be on the same Ascend NPU")
    if not residual.dtype == update.dtype == gate.dtype or residual.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("all inputs must have matching FP16, BF16 or FP32 dtype")
    if not all(t.is_contiguous() for t in (residual, update, gate)):
        raise ValueError("all inputs must be contiguous")
    out = torch.empty_like(residual)
    n = residual.numel()
    if n:
        d = residual.shape[-1]
        bd = _block(d)
        bf16 = residual.dtype == torch.bfloat16
        if gate.numel() == n:
            ntask = n // bd
            np = min(NUM_PROGRAMS, ntask)
            _flat[(np,)](residual, update, gate, out, ntask, bf16, bd, np, enable_fp_fusion=False)
        else:
            m = n // d
            np = min(NUM_PROGRAMS, m)
            _rows[(np,)](
                residual, update, gate, out, m, d, d // bd, bf16, bd, np, enable_fp_fusion=False
            )
    return out
