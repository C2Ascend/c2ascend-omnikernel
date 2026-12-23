# 相邻坐标的旋转位置编码

`rotary_embedding(x, cos, sin, interleaved)` 对每个头的相邻偶数和奇数坐标做二维旋转。各个头共用同一张 token 角度表。需要左右半区配对时可使用 [LTX-2 半区旋转](ltx2_split_rotary.md)。

## 接口与计算

- `x[T,H,D]` 为 BF16，头宽 `D` 为正偶数。`cos[T,D/2]` 与 `sin[T,D/2]` 使用相同的 BF16、FP16 或 FP32 类型。三个张量位于同一昇腾 NPU。
- 按赛题接口传入 `interleaved=False`，表示使用半宽的三角表。其他取值抛出 `ValueError`。
- 对相邻坐标 `a,b`，用 FP32 计算 `a*cos - b*sin` 与 `a*sin + b*cos`，将结果交错写回新的同形 BF16 张量。

当输入连续且地址和行步幅允许两两打包时，一次按 INT32 读写两个 BF16 值。其余布局按实际步幅读入，在块内拆分和组合坐标。

## 复测

测试覆盖尾块、非连续头切片和存储起点偏移一个 BF16 元素的连续视图。基准输入为 `[1024,16,128]`。BF16 的绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k rotary_embedding
uv run --no-sync python -m c2ascend_bench --op rotary_embedding
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/rotary_embedding.py) · [参考与用例](../../validation/rotary_embedding.py) · [FlagOS 第 35 题来源](../../THIRD_PARTY_NOTICES.md)
