# 逐 token 选择调制参数和门控向量

当两组调制参数共享同一序列时，可以在归一化过程中按 token 选取参数。返回的门控向量可直接用于后续残差更新。

```python
from c2ascend_omnikernel.ops.layernorm_scale_shift_gate_select01 import layernorm_scale_shift_gate_select01

y, gate = layernorm_scale_shift_gate_select01(
    x, weight, bias, scale0, shift0, gate0, scale1, shift1, gate1, index, 1e-5
)
```

## 接口与计算

- 所有张量位于同一昇腾 NPU。`x[B,L,C]` 连续，每行不超过 64 KiB，`C > 0`。可选的 `weight[C]` 和 `bias[C]` 均可分别设为 `None`。
- 两组 `scale`、`shift`、`gate` 都是 `[B,C]`。支持 FP16、BF16、FP32。布尔或整数 `index[B,L]` 取零时选第 0 组，非零时选第 1 组。
- 以 FP32 沿通道做 LayerNorm，方差使用总体方差，`eps` 为有限正数。依次施加可选的权重和偏置，再计算 `y = norm * (1 + scale) + shift`。两个输出均为与 `x` 同类型的连续 `[B,L,C]` 张量。

对无仿射参数的长序列，内核可在多个 token 之间复用两组调制参数。非连续的参数或索引通过各自的步幅访问。

## 复测

基准输入为 BF16 的 `[1,1024,3072]`。另测仅有权重、仅有偏置、带步幅的索引和正负非零索引。两个输出分别判定，绝对与相对容差按 BF16、FP16、FP32 依次为 0.015、0.01、0.0001。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k layernorm_scale_shift_gate_select01
uv run --no-sync python -m c2ascend_bench --op layernorm_scale_shift_gate_select01
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/layernorm_scale_shift_gate_select01.py) · [参考与用例](../../validation/layernorm_scale_shift_gate_select01.py) · [FlagOS 第 130 题来源](../../THIRD_PARTY_NOTICES.md)
