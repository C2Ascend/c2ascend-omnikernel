# LTX-2 的半区旋转位置编码

`ltx2_split_rotary(x, cos, sin)` 将每个注意力头沿最后一维分成等长的左右两半，再将相同位置的两个坐标作为一对旋转。每个头有自己的角度表。

## 接口与计算

- BF16 输入 `x[B,T,H*D]`。头数 `H` 为正，头宽 `D` 为正偶数。
- `cos` 和 `sin` 均为 `[B,H,T,D/2]`，两者类型相同，支持 BF16、FP16 和 FP32。三个张量放在同一昇腾 NPU 上。非连续输入会在启动前转成连续张量，计时包含这部分开销。
- 记左右两半为 `a` 和 `b`。输出左半是 `BF16(a*cos) - b*sin`，右半是 `BF16(b*cos) + a*sin`。保留乘余弦后的 BF16 舍入，其余运算用 FP32，最终返回与 `x` 同形的 BF16 张量。

每个块处理同一个头的一段连续时间步，按 `[B,H,T,D/2]` 顺序读取角度表，同时写出两个半区。半区宽度超过 256 时再沿列分块。完整块省去边界掩码，尾块只读写有效的时间步和列。

## 复测

测试包括四分之一圈旋转、FP16 角度表、半区宽度 1、37 和 258、带步幅的输入和空序列。基准采用 1 个样本、1024 个 token、16 个头、头宽 128。昇腾专用的 `long_sequence` 将 token 数增至 4096、头数增至 32。BF16 的绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync python examples/demo.py --op ltx2_split_rotary
uv run --no-sync pytest tests -k ltx2_split_rotary
uv run --no-sync python -m c2ascend_bench --op ltx2_split_rotary
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/ltx2_split_rotary.py) · [参考与用例](../../validation/ltx2_split_rotary.py) · [FlagOS 第 99 题来源](../../THIRD_PARTY_NOTICES.md)
