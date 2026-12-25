# C2Ascend OmniKernel

[中文](README.md) · [Operator catalog](README.md#算子目录) · [Issues](https://github.com/C2Ascend/c2ascend-omnikernel/issues/new/choose)

Explore **22 diffusion inference operators for Ascend NPUs**. Each operator has a Triton implementation, an independent PyTorch reference and named test cases. You can run the references on a CPU without downloading model weights.

OmniKernel is the first project from [C2Ascend](https://github.com/C2Ascend), a community jointly launched by 上海国创驭算智能人工智能科技有限公司 and 深圳光明实验室.

**Origins and initial contributions**　The first 22 operators come from the diffusion tasks in Track 1 of the [FlagOS competition](https://flagos.io/race-detail-season2?id=782kzq4m), Season 2. The project team adapted 21 operators from its competition submissions and `group_norm_silu` from [FlagGems-sglang PR #127](https://github.com/flagos-ai/FlagGems-sglang/pull/127). See the [sources and license notices](THIRD_PARTY_NOTICES.md).

**Community collaboration**　Share use cases in [Discussions](https://github.com/C2Ascend/c2ascend-omnikernel/discussions), report issues or test results in [Issues](https://github.com/C2Ascend/c2ascend-omnikernel/issues), or submit a pull request with code, tests or documentation. [Maintainers](MAINTAINERS.md) coordinate reviews and releases. They check results from Ascend hardware before merging changes that affect device behavior.

## Start with Z-Image QK normalization

Slicing Q from a fused QKV tensor leaves gaps between tokens. The kernel reads that view directly. The demo compares this path with a contiguous copy of the same values.

Install [uv](https://docs.astral.sh/uv/) and clone the source. Use separate checkouts for CPU and NPU tests to keep the device stack intact.

```sh
git clone https://github.com/C2Ascend/c2ascend-omnikernel.git
cd c2ascend-omnikernel
```

### CPU reference

```sh
uv sync --locked --group cpu
uv run --no-sync python examples/demo.py --reference-only
uv run --no-sync pytest -q -m "not npu"
```

For shape `[1, 257, 8, 128]`, the token stride changes from 3072 to 1024 after the copy. This mode runs the PyTorch reference only.

### Ascend validation

Start in a fresh checkout with a compatible CANN, PyTorch, torch_npu and Ascend Triton installation. See the [environment guide](docs/verification.md#ascend) for the previously tested 910B2 stack. Replace the interpreter path below with the one that has your device packages. Skip the first command if your project already has a configured NPU virtual environment.

```sh
uv venv --python /path/to/ascend/python --system-site-packages
uv sync --locked --inexact --python .venv/bin/python
uv run --no-sync python examples/demo.py --op zimage_qk_rmsnorm
uv run --no-sync pytest tests -m npu --require-npu -q -rs
uv run --no-sync python -m c2ascend_bench --op zimage_qk_rmsnorm --output runs/zimage.json
```

Strict mode fails if no NPU test is selected or any selected NPU test is skipped or fails. The benchmark checks the first call and the last sample of each round outside the timed section. Use a new output path for each run. The ratio compares median eager and kernel latency on the same device and input. It does not predict end-to-end model speedup.

The new strict checks still need a hardware run. Index validation in #96 and small spatial inputs in #144 can make these paths slower than eager PyTorch. Operator #132 requires the Ascend Triton CANN extension.

## Explore and contribute

- [Implementations](src/c2ascend_omnikernel/ops) · [References and inputs](validation) · [Operator contracts](docs/operators)
- [Roadmap](ROADMAP.md) · [Contribution guide](CONTRIBUTING.md)

Issues and pull requests are welcome. Include the operator, input shape, strides, dtype, software versions, hardware and reproduction steps. Remove private data and identify any tests you could not run.

## License

Project code and documentation are available under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream attribution and terms. This license grants no rights to the publishers’ logos or trademarks.
