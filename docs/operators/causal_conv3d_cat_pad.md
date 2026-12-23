# causal_conv3d_cat_pad

为视频 VAE 的因果 3D 卷积准备连续输入。缓存帧占用时间维前侧的部分填充位置，剩余位置和空间边缘填零。

## 接口

`causal_conv3d_cat_pad(x, cache_x, padding)` 返回连续的 `[B, C, T + front, H + 2*top, W + 2*left]` 张量。

- 当前帧 `x` 形状为 `[B, C, T, H, W]`。缓存 `cache_x` 形状为 `[B, C, Tc, H, W]`，无历史帧时传入时间维长度为 0 的张量。
- `padding` 按左、右、上、下、前、后排列。要求六个非负整数、左右及上下分别对称、后侧为 0、前侧至少为 Tc。时间维顺序是 `front - Tc` 帧零、Tc 帧缓存、T 帧输入。
- 张量在同一 NPU，支持 FP16、BF16 和 FP32。输出按两路输入提升类型。两路输入先整理成连续存储，以避免非连续切片的跨行掩码访存问题。小幅面整面采集，较大幅面分块复制。必要的布局拷贝计入耗时。

若需要通道在内存中连续或同时生成下一块缓存，请使用 [cat_pad_channels_last_3d](cat_pad_channels_last_3d.md)。

## 验证

参考路径先按时间拼接再补零，按元素精确对比。覆盖缓存恰好抵消前侧填充、无缓存帧、非连续输入、混合类型、空宽度和不合法的填充。基准输入为 BF16 `[1, 64, 8, 32, 48]`，缓存两帧。

```bash
uv run --no-sync pytest tests -k causal_conv3d_cat_pad
uv run --no-sync python -m c2ascend_bench --op causal_conv3d_cat_pad
```

来源为 FlagOS 赛季二赛道一第 144 题。环境与测量范围见[复测指南](../verification.md#ascend)。请逐形状核对计时结果，尤其关注小幅面分支的开销。

[昇腾实现](../../src/c2ascend_omnikernel/ops/causal_conv3d_cat_pad.py) · [参考与用例](../../validation/causal_conv3d_cat_pad.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
