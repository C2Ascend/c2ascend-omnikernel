"""Run portable reference checks everywhere and real kernel checks on Ascend."""

import ast
from importlib.util import find_spec
import inspect

import pytest
import torch

from c2ascend_bench import (
    OPERATORS,
    ROOT,
    configure_npu,
    load_op,
    outputs,
    reference_call,
    validation,
    verify,
)


OPS_DIR = ROOT / "src" / "c2ascend_omnikernel" / "ops"


def test_catalog_is_complete():
    assert set(OPERATORS) == {p.stem for p in OPS_DIR.glob("*.py")}
    assert set(OPERATORS) == {p.stem for p in (ROOT / "docs" / "operators").glob("*.md")}
    assert OPERATORS


@pytest.mark.parametrize("name", OPERATORS)
def test_signature_and_cases(name):
    spec = validation(name)
    source = (OPS_DIR / f"{name}.py").read_text(encoding="utf-8")
    [entry] = [
        n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    signature = inspect.signature(spec.reference)
    assert [p.arg for p in entry.args.args] == list(signature.parameters)
    torch.manual_seed(42)
    seen = set()
    for label, args in spec.cases("cpu"):
        assert label and label not in seen
        seen.add(label)
        signature.bind(*args)
        for tensor in outputs(spec.reference(*args)):
            assert tensor.device.type == "cpu"
            assert torch.isfinite(tensor).all(), label
    assert "benchmark" in seen and len(seen) > 1
    for args, expected in spec.invalid_cases("cpu"):
        signature.bind(*args)
        assert expected is None or issubclass(expected, Exception)


def test_zimage_qk_rmsnorm_layout_pair():
    spec = validation("zimage_qk_rmsnorm")
    cases = spec.cases("cpu")
    _, a = next(cases)
    _, b = next(cases)
    assert not a[0].is_contiguous() and b[0].is_contiguous()
    assert torch.equal(a[0], b[0])
    torch.testing.assert_close(spec.reference(*a), spec.reference(*b), rtol=0, atol=0)


def test_ltx2_split_rotary_quarter_turn():
    spec = validation("ltx2_split_rotary")
    x = torch.tensor([[[1, 2, 3, 4]]], dtype=torch.bfloat16)
    c = torch.zeros(1, 1, 1, 2)
    expected = torch.tensor([[[-3, -4, 1, 2]]], dtype=x.dtype)
    assert torch.equal(spec.reference(x, c, 1 - c), expected)


def test_fused_pack_qkv_repeats_preserve_order():
    spec = validation("fused_pack_qkv")
    x = torch.arange(6).view(2, 3, 1, 1).float()
    indices = torch.tensor([5, 2, 2, 0], dtype=torch.int32)
    packed = spec.reference(x, x + 10, x + 20, indices)
    for i, value in enumerate(packed):
        assert value.shape == (4, 1, 1)
        assert torch.equal(value.flatten(), indices.float() + 10 * i)


def test_indexed_scale_shift_rounds_before_adding_shift():
    spec = validation("indexed_scale_shift")
    # 1 + 2^-8 is exactly between two BF16 numbers. Round-to-even selects 1.
    x = torch.tensor([[256.0], [1.0]], dtype=torch.bfloat16)
    shift = torch.tensor([[4.0], [-256.0]], dtype=x.dtype)
    scale = torch.tensor([[1.0], [2**-8]], dtype=x.dtype)
    y = spec.reference(x, shift, scale, torch.tensor([1, 0]))
    assert torch.equal(y, torch.tensor([[0.0], [6.0]], dtype=x.dtype))


def test_rmsnorm_tanh_residual_outlier_limits():
    spec = validation("rmsnorm_tanh_residual")
    expected = torch.zeros(10001, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0] = 0.08
    verify(spec, actual, expected)
    with pytest.raises(AssertionError):
        verify(spec, actual[:10000], expected[:10000])
    actual[0] = 0.125
    with pytest.raises(AssertionError):
        verify(spec, actual, expected)


@pytest.fixture(scope="module")
def device():
    if find_spec("torch_npu") is None:
        pytest.skip("torch_npu not installed, NPU operators were not executed")
    return configure_npu(0)


@pytest.mark.npu
@pytest.mark.parametrize("name", OPERATORS)
def test_npu_outputs(name, device):
    torch.manual_seed(42)
    spec = validation(name)
    op = load_op(name)
    for label, args in spec.cases(device):
        expected = reference_call(spec, args)()
        actual = op(*args)
        try:
            verify(spec, actual, expected)
            if name == "pack_qkv_destination_major" and args[-1] is not None:
                assert actual is args[-1]
            if name == "fused_pack_qkv" and actual[0].numel():
                q, k, v = actual
                assert all(t.is_contiguous() for t in actual)
                assert k.storage_offset() - q.storage_offset() == q.numel()
                assert v.storage_offset() - k.storage_offset() == q.numel()
                assert len({t.untyped_storage().data_ptr() for t in actual}) == 1
        except (ValueError, AssertionError) as exc:
            raise AssertionError(f"{name}/{label}: {exc}") from exc


@pytest.mark.npu
@pytest.mark.parametrize("name", OPERATORS)
def test_npu_unsupported_inputs(name, device):
    spec = validation(name)
    op = load_op(name)
    for args, exception in spec.invalid_cases(device):
        if exception is None:
            assert op(*args) is None
        else:
            with pytest.raises(exception):
                op(*args)
