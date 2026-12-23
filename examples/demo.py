"""Inspect diffusion inputs or compare Ascend and PyTorch on the same device."""

import argparse
from pathlib import Path
import sys

import torch

# Direct execution avoids collisions with a third-party package named examples.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c2ascend_bench import OPERATORS, compare, configure_npu, load_op, outputs, validation


def tensor_info(t):
    return f"shape={tuple(t.shape)}  stride={t.stride()}  dtype={t.dtype}  device={t.device}"


def preview(spec, args):
    for i, t in enumerate(outputs(spec.reference(*args))):
        if not torch.isfinite(t).all():
            raise ValueError("参考输出包含非有限值")
        print(f"  参考输出 {i}  {tensor_info(t)}")


def show_measurement(report):
    for name, details in report["verified_outputs"].items():
        for i, result in enumerate(details):
            print(
                f"  {name} 输出 {i}  shape={result['shape']}  stride={result['stride']}  "
                f"最大绝对误差={result['max_abs_error']:.6g}  "
                f"atol={result['atol']}  rtol={result['rtol']}  通过"
            )
    print(f"  首次调用与 {len(report['round_verified_outputs'])} 轮末次采样均已核对")
    for name, values in report["steady"].items():
        print(f"  {name:>16}  中位数 {values['median_us']:.2f} μs  P90 {values['p90_us']:.2f} μs")
    print(f"  参考与昇腾的中位耗时比 {report['speedup']:.3f}×")


def demo(opts):
    device = "cpu" if opts.reference_only else configure_npu(opts.device)
    torch.manual_seed(opts.seed)
    spec = validation(opts.op)
    if opts.reference_only:
        print("仅运行 PyTorch CPU 参考，未执行或验证昇腾内核。")
    else:
        op = load_op(opts.op)
        print("昇腾同机对照，预热 5 次，测量 20 次。正式复测请使用 c2ascend_bench。")
    wanted = {opts.case} if opts.case else None
    if not opts.reference_only and wanted is None:
        wanted = set(getattr(spec, "DEMO_CASES", ("benchmark",)))
    for label, args in spec.cases(device):
        if wanted is not None and label not in wanted:
            continue
        print(f"\n{opts.op} / {label}")
        print("  首个输入  " + tensor_info(args[0]))
        if opts.reference_only:
            preview(spec, args)
        else:
            report = compare(spec, op, args, warmup=5, repeat=20, rounds=1)
            show_measurement(report)
        if wanted is not None:
            wanted.remove(label)
            if not wanted:
                return
    if wanted:
        raise ValueError("未找到指定用例，请用 --reference-only 查看用例名。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=OPERATORS, default="zimage_qk_rmsnorm")
    parser.add_argument("--case", help="Run a named input instead of the default demonstration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--reference-only", action="store_true", help="CPU reference only, no NPU timing"
    )
    opts = parser.parse_args()
    if opts.device < 0:
        parser.error("设备编号不能为负")
    try:
        demo(opts)
    except (ImportError, OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
