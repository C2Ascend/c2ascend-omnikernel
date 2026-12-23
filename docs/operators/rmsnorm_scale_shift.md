# 加权 RMSNorm 与 BF16 调制

在同一个内核中完成加权 RMSNorm 和逐样本的自适应缩放与平移。

```python
from c2ascend_omnikernel.ops.rmsnorm_scale_shift import rmsnorm_scale_shift

y = rmsnorm_scale_shift(x, weight, scale, shift, 1e-6)
```

## 接口与计算

- 所有输入张量均为同一昇腾 NPU 上的 BF16。`x[B,S,D]` 的 `D` 为 2048 或 4096，`weight[D]` 按通道共享，`scale[B,1,D]` 和 `shift[B,1,D]` 沿序列广播。
- 按参考函数的计算顺序，先用 FP32 完成 `x * rsqrt(mean(x²) + eps) * weight`，其中 `eps` 为有限正数。权重乘法之后统一舍入为 BF16。随后按 BF16 计算 `norm * (1 + scale) + shift`。
- 输出为 BF16，形状与 `x` 一致。输入非连续时，先使用步幅拷贝内核准备连续张量，拷贝开销计入算子耗时。

序列长度是 8 的倍数时，按隐藏维大小成组处理多行。其他长度逐行计算，各行共享所在样本的调制向量。

## 复测

基准使用 `[1,1024,2048]`。另测单行、4096 维的跨样本广播和非连续激活与权重。绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k rmsnorm_scale_shift
uv run --no-sync python -m c2ascend_bench --op rmsnorm_scale_shift
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/rmsnorm_scale_shift.py) · [参考与用例](../../validation/rmsnorm_scale_shift.py) · [FlagOS 第 136 题来源](../../THIRD_PARTY_NOTICES.md)
