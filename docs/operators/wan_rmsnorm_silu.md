# wan_rmsnorm_silu

WAN VAE 中，每个时空位置沿通道轴归一化，再执行通道仿射和 SiLU。内核按通道分块，在 FP32 中完成归约和激活，并按原始步幅写出。

## 接口

`wan_rmsnorm_silu(x, gamma, bias, rms_scale, eps)` 返回与输入形状及步幅相同的张量，输出类型由 `torch.promote_types(x.dtype, gamma.dtype)` 决定。

- `x` 为 `channels_last_3d` 的 `[B, C, T, H, W]` 张量，通道数在 1 到 1024 之间，类型为 BF16、FP16 或 FP32。
- `gamma` 与可选 `bias` 均为 `[C]`，类型与输入相同或为 FP32。所有张量位于同一 NPU。
- 先除以 `max(||x||₂, eps)`，再乘 `rms_scale` 和通道权重、加可选偏置，最后执行 SiLU。传入 `rms_scale=None` 使用通道数的平方根。`eps` 为有限正数。

## 验证

覆盖零范数、非整块通道、1024 通道上限、可选偏置和混合精度。构造负例时通过移动通道维、连续化并还原维序得到通道末置输入。按输出类型判断，绝对与相对容差相同，FP32 为 0.0001，FP16 为 0.01，BF16 为 0.015。基准输入为 BF16 `[1, 128, 8, 32, 48]`。

```bash
uv run --no-sync pytest tests -k wan_rmsnorm_silu
uv run --no-sync python -m c2ascend_bench --op wan_rmsnorm_silu
```

来源为 FlagOS 赛季二赛道一第 211 题。环境与测量范围见[复测指南](../verification.md#ascend)。

[昇腾实现](../../src/c2ascend_omnikernel/ops/wan_rmsnorm_silu.py) · [参考与用例](../../validation/wan_rmsnorm_silu.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
