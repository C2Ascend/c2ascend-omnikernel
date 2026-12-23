# LTX-2 的门控残差更新

`residual_gate_add(residual, update, gate)` 将注意力或前馈层的输出乘以门控值，再加到原残差上。返回新张量，不修改输入。

## 接口与计算

- `residual` 和 `update` 形状相同，至少有两个维度。设最后一维宽度为 `D`，`gate` 可与它们同形，也可以是前面各维均为 1 的同阶张量 `[1,…,1,D]`。
- 三个输入均须连续，在同一昇腾 NPU 上，类型同为 FP16、BF16 或 FP32。
- 先算 `update * gate` 并舍入为输入类型，再与残差相加。结果与残差同形、同类型。保留乘法后的舍入便于对照分步执行的结果。

完整门控张量按扁平块读取。广播时每个程序先取得一段门控值，再沿行方向重复使用，避免物化扩展后的张量。

## 复测

测试覆盖两种门控方式、三种输入精度、空维度和错误布局。基准采用 `[1,1024,2048]` 的 BF16 残差及 `[1,1,2048]` 门控。绝对和相对容差相同，FP16 用 0.01，BF16 用 0.015，FP32 用 0.0001。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k residual_gate_add
uv run --no-sync python -m c2ascend_bench --op residual_gate_add
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/residual_gate_add.py) · [参考与用例](../../validation/residual_gate_add.py) · [FlagOS 第 73 题来源](../../THIRD_PARTY_NOTICES.md)
