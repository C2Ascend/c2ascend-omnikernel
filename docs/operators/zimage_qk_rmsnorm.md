# Z-Image 的逐头 QK RMSNorm

用 `zimage_qk_rmsnorm(x, weight, eps)` 处理一个 Q 或 K 张量。对于已融合的 QKV，取出切片后可以直接调用，无需先将它复制为连续张量。

```python
from c2ascend_omnikernel.ops.zimage_qk_rmsnorm import zimage_qk_rmsnorm

q = qkv[:, :, 0]  # qkv 的形状为 [B, S, 3, H, 128]
normalized_q = zimage_qk_rmsnorm(q, weight, 1e-6)
```

## 接口与计算

- 同一昇腾 NPU 上的 BF16 输入 `x[B,S,H,128]` 和连续权重 `weight[128]`。同一个 token 内的头紧密排列，最后两维步幅为 `(128, 1)`，允许 token 之间留有空隙。
- 每个头独立计算 `x / sqrt(mean(x²) + eps)`，其中 `eps > 0`。归约用 FP32，归一化结果舍入到 BF16 后再乘权重。输出为新分配的同形、连续 BF16 张量。
- 头维度不等于 128 或权重不连续时返回 `None`。其他不符合输入约定的情形应由调用方修正。

内核按每块 64 行复用权重。连续输入按行寻址，切片按原始步幅寻址。对最后一个不完整块用掩码控制读写。

## 复测

演示用同一份 `[1,257,8,128]` 数据比较切片与连续副本。基准输入是 `[1,1024,16,128]` 的切片。另测全零头和空序列。BF16 的绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync python examples/demo.py --op zimage_qk_rmsnorm
uv run --no-sync pytest tests -k zimage_qk_rmsnorm
uv run --no-sync python -m c2ascend_bench --op zimage_qk_rmsnorm
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/zimage_qk_rmsnorm.py) · [参考与用例](../../validation/zimage_qk_rmsnorm.py) · [FlagOS 第 177 题来源](../../THIRD_PARTY_NOTICES.md)
