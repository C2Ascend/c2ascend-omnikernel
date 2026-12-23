# Q 和 K 的逐头 LayerNorm

`qk_head_layernorm(q, k, eps)` 为扩散模型的注意力层同时处理 Q 和 K。每个头独立计算统计量，不使用可训练的缩放或偏置。

## 接口与计算

- `q` 和 `k` 是同一昇腾 NPU 上同形的 BF16 张量，形状为 `[B,S,H,D]`，`D > 0`。允许非连续视图。稳定项 `eps` 必须为正。
- 沿每个头的最后一维计算均值和有偏方差，按 `(x - mean) / sqrt(var + eps)` 归一化。中间量使用 FP32。
- 返回二元组 `(q_out, k_out)`，两个输出均为连续 BF16，形状与输入相同。

二维启动网格的第二维在 Q、K 之间选择，一次启动完成两路归一化。连续输入沿行读写，非连续输入分别按两路步幅寻址。头宽无需是 2 的幂，补齐位置不参与统计。

## 复测

测试覆盖 80 维注意力头、两路步幅不同的输入、零方差和空序列。基准形状为 `[1,1024,8,128]`。两个 BF16 输出分别采用绝对和相对容差 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k qk_head_layernorm
uv run --no-sync python -m c2ascend_bench --op qk_head_layernorm
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/qk_head_layernorm.py) · [参考与用例](../../validation/qk_head_layernorm.py) · [FlagOS 第 134 题来源](../../THIRD_PARTY_NOTICES.md)
