"""Check the first call and each round's final sample of interleaved NPU calls."""

import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib import import_module
import inspect
import json
import math
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import torch


ROOT = Path(__file__).resolve().parent
OPERATORS = sorted(p.stem for p in (ROOT / "validation").glob("*.py"))
DEFAULT_TOLERANCES = {
    torch.bfloat16: (0.015, 0.015),
    torch.float16: (0.01, 0.01),
    torch.float32: (1e-4, 1e-4),
}


def validation(name):
    return import_module(f"validation.{name}")


def load_op(name):
    module = import_module(f"c2ascend_omnikernel.ops.{name}")
    return getattr(module, name)


def configure_npu(index):
    try:
        import_module("torch_npu")
        import_module("triton")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Ascend 环境不可用，请检查 torch_npu、Triton 和 CANN。{exc}") from exc
    if not torch.npu.is_available():
        raise RuntimeError("未发现可用的 Ascend NPU，请检查驱动、设备可见性与 CANN。")
    torch.npu.set_device(index)
    return torch.device(f"npu:{index}")


def case_inputs(spec, device, label):
    for key, args in spec.cases(device):
        if key == label:
            return args
    raise ValueError(f"没有用例 {label!r}，请运行演示的 --reference-only 查看可选名称。")


def describe(value):
    if not isinstance(value, torch.Tensor):
        return value
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
    }


def outputs(value):
    tensors = value if isinstance(value, tuple) else (value,)
    if not tensors or not all(isinstance(x, torch.Tensor) for x in tensors):
        raise AssertionError("Expected a tensor or a non-empty tuple of tensors")
    return tensors


def verify_tensor(spec, actual, expected):
    if getattr(spec, "EXACT", False):
        atol, rtol = 0, 0
    else:
        tolerances = getattr(spec, "TOLERANCES", DEFAULT_TOLERANCES)
        atol, rtol = tolerances[expected.dtype]
    layout = getattr(spec, "MEMORY_FORMAT", None)
    if layout is not None and not actual.is_contiguous(memory_format=layout):
        raise AssertionError(f"Expected {layout}, got stride {actual.stride()}")
    if hasattr(spec, "check_close"):
        spec.check_close(actual, expected)
    else:
        torch.testing.assert_close(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            check_stride=getattr(spec, "CHECK_STRIDE", False),
        )
    error = (actual.float() - expected.float()).abs()
    maximum = error.max().item() if error.numel() else 0.0
    if not math.isfinite(maximum):
        raise AssertionError("Non-finite error")
    return {**describe(actual), "max_abs_error": maximum, "atol": atol, "rtol": rtol}


def verify(spec, actual, expected):
    if isinstance(actual, tuple) != isinstance(expected, tuple):
        raise AssertionError("Output type mismatch")
    return [
        verify_tensor(spec, a, b) for a, b in zip(outputs(actual), outputs(expected), strict=True)
    ]


def timed_call(fn, sync):
    sync()
    start = perf_counter_ns()
    value = fn()
    sync()
    return value, (perf_counter_ns() - start) / 1000


def measure(functions, warmup, repeat, rounds, sync, *, check_round=None):
    """Rotate call order and inspect the last measured outputs outside each timed interval."""
    names = list(functions)
    for _ in range(warmup):
        for fn in functions.values():
            fn()
    sync()
    results = []
    for r in range(rounds):
        samples = {k: [] for k in names}
        last = {}
        for i in range(repeat):
            offset = (r * repeat + i) % len(names)
            for name in names[offset:] + names[:offset]:
                value, us = timed_call(functions[name], sync)
                samples[name].append(us)
                if i == repeat - 1 and check_round is not None:
                    last[name] = value
                del value
        if check_round is not None:
            check_round(r + 1, last)
        results.append(samples)
    return results


def summary(samples):
    values = sorted(samples)
    return {"median_us": median(values), "p90_us": values[math.ceil(0.9 * len(values)) - 1]}


def reference_call(spec, args):
    if hasattr(spec, "reference_inputs"):
        args = spec.reference_inputs(*args)
    return partial(spec.reference, *args)


def _first_calls(spec, functions, sync):
    expected, eager_us = timed_call(functions["eager"], sync)
    first = {"eager": eager_us}
    checked = {}
    for name, fn in functions.items():
        if name == "eager":
            continue
        result, first[name] = timed_call(fn, sync)
        checked[name] = verify(spec, result, expected)
    return first, checked


def compare(spec, op, args, warmup, repeat, rounds):
    """Reject mismatches before timing and after every measured round."""
    functions = {"eager": reference_call(spec, args), "ascend": partial(op, *args)}
    if getattr(spec, "COMPARE_CONTIGUOUS", False) and not args[0].is_contiguous():
        x, *rest = args
        functions["copy_then_ascend"] = lambda: op(x.contiguous(), *rest)
    sync = torch.npu.synchronize
    first, checked = _first_calls(spec, functions, sync)
    round_checks = []

    def check_round(number, last):
        details = {}
        for name, value in last.items():
            if name == "eager":
                continue
            try:
                details[name] = verify(spec, value, last["eager"])
            except (AssertionError, ValueError) as exc:
                raise AssertionError(f"Round {number}, {name}: {exc}") from exc
        round_checks.append(details)

    samples = measure(functions, warmup, repeat, rounds, sync, check_round=check_round)
    timings = {k: summary(x for row in samples for x in row[k]) for k in functions}
    return {
        "inputs": [describe(x) for x in args],
        "verified_outputs": checked,
        "round_verified_outputs": round_checks,
        "first_call_us": first,
        "steady": timings,
        "speedup": timings["eager"]["median_us"] / timings["ascend"]["median_us"],
        "rounds_us": samples,
    }


def source_hash(obj):
    return hashlib.sha256(Path(inspect.getfile(obj)).read_bytes()).hexdigest()


def environment(index):
    import torch_npu
    import triton

    return {
        "device": torch.npu.get_device_name(index),
        "device_index": index,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "triton": triton.__version__,
    }


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return n


def benchmark(opts):
    device = configure_npu(opts.device)
    torch.manual_seed(opts.seed)
    spec = validation(opts.op)
    op = load_op(opts.op)
    args = case_inputs(spec, device, opts.case)
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "op": opts.op,
        "case": opts.case,
        "seed": opts.seed,
        "warmup": opts.warmup,
        "repeat": opts.repeat,
        "rounds": opts.rounds,
        "environment": environment(opts.device),
        "source_sha256": source_hash(op),
        "validation_sha256": source_hash(spec),
        "runner_sha256": source_hash(benchmark),
    }
    report.update(
        compare(
            spec,
            op,
            args,
            opts.warmup,
            opts.repeat,
            opts.rounds,
        )
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True, choices=OPERATORS)
    parser.add_argument("--case", default="benchmark")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=positive, default=10)
    parser.add_argument("--repeat", type=positive, default=100)
    parser.add_argument("--rounds", type=positive, default=3)
    parser.add_argument("--output", type=Path, help="New local JSON path. Never overwrite a run.")
    opts = parser.parse_args()
    if opts.device < 0:
        parser.error("设备编号不能为负")
    if opts.output and opts.output.exists():
        parser.error(f"输出文件已存在 {opts.output}")
    try:
        report = benchmark(opts)
    except (ImportError, OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if opts.output:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        with opts.output.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        print(f"已保存原始样本 {opts.output}")
        print(json.dumps({"steady": report["steady"], "speedup": report["speedup"]}, indent=2))
    else:
        print(payload)


if __name__ == "__main__":
    main()
