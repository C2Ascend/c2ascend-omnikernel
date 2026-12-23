# 按 token 计算 Q 和 K 的逆均方根

`fused_qk_inv_rms(qkv, eps)` 从打包输入中分别计算 Q、K 的归一化因子。每个 token 得到两个标量，可在后续计算中复用。

## 接口与计算

- `qkv[B,N,3,H,D]` 是昇腾 NPU 上的连续 BF16 张量，第三维依次放 Q、K、V。头数 `H` 与头宽 `D` 均为正，`eps > 0`。
- 对每个 token，跨全部 `H*D` 个值计算 `1 / sqrt(mean(x²) + eps)`。计算和输出都用 FP32。
- 返回二元组 `(q_inv, k_inv)`，每个张量形状均为 `[B,N]`。若要逐头输出完整归一化向量，请另选对应的逐头算子。

同一内核读取 Q、K 并跳过 V。归约宽度为 2 的幂且行数可被块大小整除时可以省略掩码。其他形状通过屏蔽补齐部分并按实际宽度计算均值。

## 复测

测试覆盖全零 Q、大幅值 V、非整块的头宽、空序列和错误布局。基准输入为 `[1,4096,3,8,128]`。两个输出分别采用绝对和相对容差 0.001。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k fused_qk_inv_rms
uv run --no-sync python -m c2ascend_bench --op fused_qk_inv_rms
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/fused_qk_inv_rms.py) · [参考与用例](../../validation/fused_qk_inv_rms.py) · [FlagOS 第 128 题来源](../../THIRD_PARTY_NOTICES.md)
