# DiT 块之间的残差更新与归一化调制

一次计算产生新的残差流和进入下一个子层的调制激活。两条路径共享同一个经过 BF16 舍入的残差值。

```python
from c2ascend_omnikernel.ops.scale_residual_rmsnorm_scale_shift import scale_residual_rmsnorm_scale_shift

modulated, new_residual = scale_residual_rmsnorm_scale_shift(
    residual, update, gate, weight, scale, shift, 1e-6
)
```

## 接口与计算

- 所有张量均为同一昇腾 NPU 上的 BF16。`residual` 和 `update` 均为 `[B,S,D]`，`D` 为 2048 或 4096。传入 `weight[D]` 和逐样本的 `gate`、`scale`、`shift`，后三者的形状均为 `[B,1,D]`。
- 先在 BF16 下计算 `new_residual = residual + gate * update`。对该值做 FP32 RMSNorm 并乘权重，使用有限正数 `eps`。乘权重后转回 BF16，计算 `modulated = norm * (1 + scale) + shift`。
- 两个输出均为 `[B,S,D]`。返回顺序为调制结果在前，更新后的残差在后。

内核按序列分块处理边界行。连续输入可用平坦索引直接读写，非连续输入则分别传入每个张量的步幅。

## 复测

基准使用 `[1,1024,2048]`。另测零门控、非连续的 4096 维更新量、尾块和跨序列广播。两个输出分别检查，绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k scale_residual_rmsnorm_scale_shift
uv run --no-sync python -m c2ascend_bench --op scale_residual_rmsnorm_scale_shift
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/scale_residual_rmsnorm_scale_shift.py) · [参考与用例](../../validation/scale_residual_rmsnorm_scale_shift.py) · [FlagOS 第 138 题来源](../../THIRD_PARTY_NOTICES.md)
