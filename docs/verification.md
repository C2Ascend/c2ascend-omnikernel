# 环境与复测指南

目标是让另一位开发者用同一份代码和同一组输入，独立核对数值、返回布局和耗时。所有命令在项目根目录运行。建议为 CPU 和昇腾各准备一份干净的源码目录，避免两个环境共用 `.venv`。

## CPU 参考自检

```sh
uv sync --locked --group cpu
uv run --no-sync python examples/demo.py --reference-only --op zimage_qk_rmsnorm
uv run --no-sync pytest -q -m "not npu"
```

CPU 模式仅依赖 PyTorch 和测试工具，可以检查参考输出、特殊舍入、输入布局与测试工具自身。参考只用来生成对照值。昇腾算子不在 CPU 上执行。普通 `pytest` 输出中的 `skipped` 表示相应检查没有执行。

<a id="ascend"></a>
## 昇腾环境

本开发版的测试环境为 Ascend 910B2 单卡、CANN 9.2.1、驱动 26.1.1、Python 3.12.16、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、triton-ascend 3.6.0.post2。导入后的 Triton 模块版本为 3.6.0。这个组合用于定位测试条件，项目没有验证所有可选版本、芯片和输入。

工具从源码目录运行。使用 `python examples/demo.py` 和 `python -m c2ascend_bench`，避免环境中已有的 `examples` 或 `benchmarks` 同名包抢先导入。旧入口 `python -m benchmarks.run` 仍可在没有同名冲突的环境中转发到相同的计时实现。

1. 使用能访问 NPU 的 Linux 主机或容器。先按设备供应方提供的[安装与版本配套说明](https://www.hiascend.com/software/cann)准备驱动、固件、CANN，加载该安装对应的环境。
2. 使用与 CANN 匹配的 PyTorch、[torch_npu](https://github.com/Ascend/pytorch) 以及提供 `triton` 模块的[昇腾 Triton 后端](https://github.com/Ascend/triton-ascend)。当前项目不固定这组二进制组件的版本。不要在这个环境中启用 `cpu` 依赖组。
3. 项目元数据允许 Python 3.11 至 3.13，默认使用 3.12。根据设备栈选择解释器。若设备组件已安装在基础解释器中，可在新目录按以下示例创建可见这些组件的虚拟环境。将解释器路径替换成实际路径。

```sh
uv venv --python /path/to/ascend/python --system-site-packages
uv sync --locked --inexact --python .venv/bin/python
```

如果项目的 `.venv` 已经具备昇腾环境，只运行第二条命令。它保留已有的额外包，安装本项目与测试依赖。锁文件覆盖测试依赖与可选的 CPU 环境。执行演示、测试和计时工具时使用 `--no-sync`，避免改变已准备好的环境。

```sh
uv run --no-sync python -c "import torch, torch_npu, triton; print(torch.__version__, torch_npu.__version__, triton.__version__); print(torch.npu.is_available())"
uv run --no-sync python examples/demo.py --op zimage_qk_rmsnorm
uv run --no-sync pytest tests -m npu --require-npu -q -rs
```

第二条命令会实际调用算子，这是首个设备检查。第三条默认使用逻辑设备 0。执行前确认设备可见性，核对每条跳过原因。若 #132 缺少 `triton.language.extra.cann.extension`，需要安装提供该模块的匹配后端。其余算子可按名称单独导入和检查。#96 还会在两个流上切换调用，并和 #139 组成打包、恢复测试。#83 和 #96 在越界异常后重复调用，检查错误状态是否局限于单次调用。

设备验收使用 `--require-npu`。未选中设备测试、设备环境不可用、任一选中设备测试跳过或失败，命令均以非零状态退出。普通 CPU 测试无需该选项。单项验收只能证明选中的用例通过。

## 对照用例

每个 [验证模块](../validation) 的 `cases(device)` 生成有名称的输入，`reference` 描述相同接口下的计算。用 `--case` 指定场景。运行 `--reference-only` 可以列出该算子的 CPU 用例。仅在 NPU 生成的大块输入包括 [#96 的 `long_indices`](operators/fused_pack_qkv.md)、[#99 的 `long_sequence`](operators/ltx2_split_rotary.md)、[#132 的 `cann_slice` 和 `singleton_stride`](operators/pack_qkv_destination_major.md)。

```sh
uv run --no-sync python examples/demo.py --op ltx2_split_rotary --case quarter_turn
uv run --no-sync python examples/demo.py --op indexed_scale_shift --case strided_i64
uv run --no-sync pytest tests -m npu -k pack_qkv_destination_major --require-npu -q -rs
```

每个输出独立检查形状、dtype、设备、布局约定和数值。数值比较采用 `abs(actual - reference) <= atol + rtol * abs(reference)`。出现非有限误差或返回数量不匹配时验证失败。负例按接口分别检查异常类型和 `None` 返回。

| 适用情况 | 绝对容差 | 相对容差 | 附加规则 |
| --- | ---: | ---: | --- |
| FP32、FP16、BF16 默认值 | 0.0001、0.01、0.015 | 0.0001、0.01、0.015 | 按输出类型选择 |
| #96、#132、#139、#144、#197 | 0 | 0 | 纯搬运与补零按元素检查 |
| #128 | 0.001 | 0.001 | 两个 FP32 输出 |
| #135、#137 | 0.02 | 0.02 | 仅 #137 允许超差元素比例严格小于 0.0001，每个超差元素的绝对误差至多为 0.1 |
| #209 | 0.0005 | 0.0001 | 正弦与余弦频率网格 |

## 同机计时

```sh
uv run --no-sync python -m c2ascend_bench --op zimage_qk_rmsnorm --device 0 \
  --case benchmark --seed 42 --warmup 10 --repeat 100 --rounds 3 \
  --output runs/zimage-slice.json
```

- 对同一输入依次运行 PyTorch eager 和昇腾实现。每条路径首次调用单独记为 `first_call_us`，可能涉及编译或命中已有缓存。首次对照失败时不输出计时报告。
- `verified_outputs` 记录首调检查。`round_verified_outputs` 按轮记录各实现最后一个实测输出与同轮参考的对照。复核在计时区间外进行，失败时停止并放弃报告。此抽检不覆盖轮内的每个样本。
- 默认每条路径预热 10 次，随后 3 轮各采 100 个样本。每次轮换调用顺序，计时前后同步 NPU。墙钟计时覆盖 Python 调用、参数检查、内部布局整理、必要的分配、内核执行和完成同步。输入生成、结果校验、记录写入均在计时外。
- #177 非连续输入额外记录 `copy_then_ascend`，把转连续的拷贝放在计时内。#132 的 `reuse` 用例为两条路径各自提前分配输出，避免互相覆盖。#83、#96、#139 的索引越界检查会引入同步开销。
- `rounds_us` 包含每轮原始微秒样本。`steady` 统计全部样本的中位数和第 90 百分位，后者使用按秩向上取整法。`speedup` 为同机 eager 中位数除以昇腾中位数。小于 1 时如实记录回退。该比值仅适用于当前输入和实现。
- 不传 `--output` 时在标准输出打印 JSON。指定路径必须是新文件。原始记录保存在本地的 `runs/`，复跑请换文件名。

## 如何解读慢项

- #96 会在同一个内核中检查索引和搬运 Q、K、V。为了让非法下标在当前调用抛出异常，计时包含错误状态回读和同步。对短索引和小行宽，固定开销可能超过合并搬运节省的时间。
- #144 的非连续输入在计时内转连续。小幅面时，分配和一次 Triton 启动也可能比 PyTorch 的拼接、补零更耗时。
- #132 的默认布局、单头和大块多头输入使用不同的分块或数据通路，应单独复测 `benchmark`、`singleton_stride` 和 `cann_slice`。#99 要结合头宽和时间长度复测。
- 对比两个实现时，尽量在同一个进程内，让旧实现、新实现和参考处理同一组输入并轮换执行。旧实现与新实现的耗时之比说明改动带来的变化，参考与新实现的耗时之比用于判断是否快于 PyTorch。

## 结果复核

基准会记录启动时间、设备型号、逻辑设备编号、Python 与主要包版本、输入描述、种子、实现及验证文件的 SHA-256、输出误差和计时数据。复测人需补充驱动、固件、CANN、后端发行包、构建来源和设备负载状况。若软件栈或输入不同，分组报告。

发布前，从独立检出复跑并比对源码哈希。每项公开结果应能对应具体输入、设备、基线、样本量、误差和限制。将已复核且去除本机标识的摘要写入 `results/<run>.json`。待验证、未通过或存在分歧的项单独说明。任何算子级计时都不能推算模型端到端收益。
