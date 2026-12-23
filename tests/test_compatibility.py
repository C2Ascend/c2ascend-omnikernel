"""Check module isolation, benchmark accounting and composition across kernels."""

from importlib.util import find_spec
import runpy
import subprocess
import sys

import pytest
import torch

from c2ascend_bench import (
    ROOT,
    case_inputs,
    compare,
    configure_npu,
    load_op,
    measure,
    reference_call,
    summary,
    validation,
    verify,
)


def test_independent_imports():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, c2ascend_omnikernel.ops; "
            "assert 'triton' not in sys.modules and 'torch_npu' not in sys.modules",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_benchmark_entry_is_independent_of_benchmarks_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "benchmarks", None)
    monkeypatch.setitem(sys.modules, "benchmarks.run", None)
    runner = runpy.run_path(str(ROOT / "c2ascend_bench.py"))
    assert runner["ROOT"] == ROOT
    assert "fused_pack_qkv" in runner["OPERATORS"]
    demo = runpy.run_path(str(ROOT / "examples/demo.py"))
    assert demo["compare"] is compare
    legacy = runpy.run_path(str(ROOT / "benchmarks/run.py"))
    assert legacy["compare"] is compare
    assert legacy["validation"] is validation


def test_demo_from_script_path(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/demo.py"), "--reference-only",
         "--op", "ltx2_split_rotary", "--case", "quarter_turn"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ltx2_split_rotary / quarter_turn" in result.stdout


def test_npu_required_for_benchmark(tmp_path):
    if find_spec("torch_npu") is not None:
        pytest.skip("CPU-only error path")
    output = tmp_path / "measure.json"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "c2ascend_bench",
            "--op",
            "zimage_qk_rmsnorm",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode != 0 and "torch_npu" in run.stderr
    assert not output.exists()


def test_benchmark_excludes_warmup_and_alternates():
    events = []
    fns = {k: (lambda key=k: events.append(key)) for k in ("reference", "test")}
    samples = measure(fns, warmup=1, repeat=2, rounds=2, sync=lambda: None)
    assert events == ["reference", "test"] + ["reference", "test", "test", "reference"] * 2
    assert len(samples) == 2
    assert all(len(row[k]) == 2 for row in samples for k in fns)
    assert summary(range(1, 11)) == {"median_us": 5.5, "p90_us": 9}


def test_bad_result_stops_before_timing(monkeypatch):
    # Exercise the control flow only. No timings from this test are performance data.
    class Backend:
        @staticmethod
        def synchronize():
            pass

    monkeypatch.setattr(torch, "npu", Backend, raising=False)
    calls = []
    spec = validation("residual_gate_add")
    args = (torch.ones(2, 2),) * 3

    def wrong(*args):
        calls.append(1)
        return args[0]

    with pytest.raises(AssertionError):
        compare(spec, wrong, args, warmup=10, repeat=5, rounds=1)
    assert len(calls) == 1


def test_strict_outputs_and_layout():
    x = torch.ones(2, 2)
    with pytest.raises(AssertionError):
        verify(validation("fused_pack_qkv"), x + 1e-6, x)
    with pytest.raises(AssertionError):
        verify(validation("zimage_qk_rmsnorm"), x.t(), x)
    with pytest.raises((ValueError, AssertionError)):
        verify(validation("fused_pack_qkv"), (x, x), (x, x, x))
    with pytest.raises(AssertionError):
        verify(validation("wan_rmsnorm_silu"), x.t(), x)


def test_pack_qkv_destination_major_independent_buffers():
    spec = validation("pack_qkv_destination_major")
    args = case_inputs(spec, "cpu", "reuse")
    eager = reference_call(spec, args)
    expected = eager()
    assert torch.isfinite(expected).all()
    assert expected.data_ptr() != args[-1].data_ptr()
    assert torch.isnan(args[-1]).all()
    assert eager().data_ptr() == expected.data_ptr()


def test_empty_width_cache_is_empty_and_padding_is_zero():
    spec = validation("cat_pad_channels_last_3d")
    data, cache = spec.reference(*case_inputs(spec, "cpu", "empty_width"))
    assert data.shape == (1, 4, 2, 5, 2)
    assert torch.count_nonzero(data) == 0
    assert cache.shape == (1, 4, 1, 3, 0)


def round_trip(pack, unpack, device):
    qkv = torch.arange(3 * 2 * 4 * 3 * 8, device=device, dtype=torch.float32).reshape(3, 2, 4, 3, 8)
    idx = torch.tensor([5, 0, 7, 3], device=device)
    inverse = torch.tensor([1, -1, -1, 3, -1, 0, -1, 2], device=device)
    for source, packed in zip(qkv, pack(*qkv, idx), strict=True):
        restored = unpack(packed, inverse, 2, 4)
        valid = (inverse >= 0).view(2, 4, 1, 1)
        torch.testing.assert_close(restored, torch.where(valid, source, 0), atol=0, rtol=0)


def test_reference_pack_scatter_roundtrip():
    round_trip(
        validation("fused_pack_qkv").reference, validation("scatter_to_padded").reference, "cpu"
    )


@pytest.fixture(scope="module")
def device():
    if find_spec("torch_npu") is None:
        pytest.skip("requires a working Ascend environment")
    return configure_npu(0)


@pytest.mark.npu
def test_fused_pack_qkv_stream_switch(device):
    pack = load_op("fused_pack_qkv")
    unpack = load_op("scatter_to_padded")
    round_trip(pack, unpack, device)
    for step in range(2):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            qkv = torch.randn((3, 2, 4, 3, 8), device=device)
            idx = torch.arange(8, device=device)[::2] if step else torch.arange(4, device=device)
            actual = pack(*qkv, idx)
            expected = validation("fused_pack_qkv").reference(*qkv, idx)
            verify(validation("fused_pack_qkv"), actual, expected)
        stream.synchronize()


@pytest.mark.npu
@pytest.mark.parametrize(
    "name,error", [("fused_pack_qkv", ValueError), ("indexed_scale_shift", IndexError)]
)
def test_index_error_recovery(device, name, error):
    spec = validation(name)
    op = load_op(name)
    # Exercise fresh storage and the current stream after a failed call on another stream.
    for stream in (torch.npu.Stream(), torch.npu.current_stream()):
        with torch.npu.stream(stream):
            data = torch.randn(84, 64, device=device, dtype=torch.bfloat16)
            if name == "fused_pack_qkv":
                args = (data.view(1, 84, 1, 64),) * 3
            else:
                args = (data, data[:4], data[4:8])
            invalid = torch.tensor([2**32 + 1] + [0] * 83, device=device)
            with pytest.raises(error):
                op(*args, invalid)
            valid = torch.arange(84, device=device) % 4
            verify(spec, op(*args, valid), spec.reference(*args, valid))
        stream.synchronize()


@pytest.mark.npu
@pytest.mark.parametrize("alias", [False, True])
def test_pack_qkv_destination_major_preserves_out(device, alias):
    op = load_op("pack_qkv_destination_major")
    qkv = torch.randn((3, 11, 4, 64), dtype=torch.bfloat16, device=device)
    out = (qkv if alias else torch.empty_like(qkv)).view(2, 11, 2, 192)
    spec = validation("pack_qkv_destination_major")
    expected = spec.reference(*qkv, 2, None)
    assert op(*qkv, 2, out) is out
    verify(spec, out, expected)
