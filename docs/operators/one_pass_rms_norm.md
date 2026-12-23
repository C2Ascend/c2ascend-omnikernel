# 单趟 RMSNorm

将最后一维的均方根归一化与权重乘法融合。归约时展平所有前导维度，输出恢复原始形状。

```python
from c2ascend_omnikernel.ops.one_pass_rms_norm import one_pass_rms_norm

y = one_pass_rms_norm(x, w, 1e-6)
```

## 接口与计算

- `x[...,D]` 和 `w[D]` 在同一昇腾 NPU 上，支持 BF16、FP16 和 FP32，`D > 0`。非连续输入会先转为连续布局。
- 对每行计算 `x * rsqrt(mean(x²) + eps) * w`，`eps` 为有限正数。归约和权重乘法都用 FP32，最终输出转换到 `x` 的类型。

短序列可按行并行。长序列把多行分成一块并共享权重，非二次幂维度使用掩码处理。超过 4096 维时，内核在完成归约后才载入权重，每块处理一行。单行仍需满足后端的块容量限制。

## 复测

基准使用 BF16 的 `[1,1024,2048]`。另测全零行、4608 维宽行和转置得到的非连续输入。绝对及相对容差按 BF16、FP16、FP32 依次为 0.015、0.01、0.0001。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k one_pass_rms_norm
uv run --no-sync python -m c2ascend_bench --op one_pass_rms_norm
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/one_pass_rms_norm.py) · [参考与用例](../../validation/one_pass_rms_norm.py) · [FlagOS 第 131 题来源](../../THIRD_PARTY_NOTICES.md)
