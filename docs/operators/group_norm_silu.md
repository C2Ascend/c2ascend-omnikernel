# group_norm_silu

扩散模型 U-Net 或 VAE 中，归一化后的特征常接 SiLU 激活。本算子在同一个 Triton 内核中完成组内统计、逐通道仿射和激活，省去单独写回归一化结果。

## 接口

`group_norm_silu(x, weight, bias, num_groups, eps)` 返回与 `x` 形状、类型相同的连续张量。

- `x` 为 `[N, C, ...]`，`weight`、`bias` 均为 `[C]`。张量位于同一 NPU，支持 FP16、BF16 和 FP32。
- 分组数是通道数的正因数。每个样本独立分组，统计范围覆盖组内所有通道和空间位置。与 PyTorch GroupNorm 一致，整个批次内每组仅有一个值时拒绝输入。`eps` 为有限正数。
- 输入不连续时先按步幅整理。组内先减去一个样本值，再以 FP32 累加一阶、二阶矩。分块输出时合并仿射与 SiLU。

## 验证

以 PyTorch FP32 GroupNorm 接 SiLU 为基线。用例覆盖常量输入、空间维转置和非整块通道，基准输入为 BF16 `[2, 128, 32, 32]`，32 组。绝对和相对容差相同，FP32 为 0.0001，FP16 为 0.01，BF16 为 0.015。

```bash
uv run --no-sync pytest tests -k group_norm_silu
uv run --no-sync python -m c2ascend_bench --op group_norm_silu
```

来源为 FlagOS 赛季二赛道一第 72 题，使用 [FlagGems-sglang PR #127](https://github.com/flagos-ai/FlagGems-sglang/pull/127) 的标准 Triton 启动方式。环境与测量范围见[复测指南](../verification.md#ascend)。

[昇腾实现](../../src/c2ascend_omnikernel/ops/group_norm_silu.py) · [参考与用例](../../validation/group_norm_silu.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
