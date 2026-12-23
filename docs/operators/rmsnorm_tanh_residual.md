# 带 tanh 门控的 RMSNorm 残差更新

用门控值控制归一化后的更新量。若门控向量全零，输出应保留原残差。

```python
from c2ascend_omnikernel.ops.rmsnorm_tanh_residual import rmsnorm_tanh_residual

y = rmsnorm_tanh_residual(x, gate, residual, weight, 1e-6)
```

## 接口与计算

- 所有输入张量均为同一昇腾 NPU 上的 BF16。`x[...,D]` 与 `residual` 形状相同，`weight[D]` 按通道共享，`D > 0`。`gate[...,D]` 展平后的行数为正且整除输入行数，每个门控行对应连续的一组输入行。
- 不满足以上约定时返回 `None`。`eps` 须为有限正数。
- 先归一化再乘权重，两步分别舍入为 BF16。门控的 tanh 在 FP32 中计算，舍入为 BF16 后与加权结果相乘，再加上残差。输出与输入同形、同类型。

内核通过指数函数求 tanh，在绝对值小于 0.01 时用输入近似。长序列可在一块中处理相邻两行。带步幅的张量分别按自身布局读取。

## 复测

基准使用 `x[1024,2048]` 和两行门控。另测零门控、正负饱和与非连续布局。绝对及相对容差均为 0.02。为覆盖残差相消，只允许少于 0.01% 的元素超出该阈值，且这些元素的绝对误差均不得超过 0.1。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k rmsnorm_tanh_residual
uv run --no-sync python -m c2ascend_bench --op rmsnorm_tanh_residual
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/rmsnorm_tanh_residual.py) · [参考与用例](../../validation/rmsnorm_tanh_residual.py) · [FlagOS 第 137 题来源](../../THIRD_PARTY_NOTICES.md)
