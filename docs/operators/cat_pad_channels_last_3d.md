# cat_pad_channels_last_3d

为 WAN VAE 分块推理准备通道连续的卷积输入。算子把历史帧、当前块与零填充直接写入 `channels_last_3d` 布局，还可以在同一次启动中产生下一块的缓存。

## 接口

`cat_pad_channels_last_3d(x, cache_x, padding, keep_cache_t)` 采用逻辑形状 `[B, C, T, H, W]`。当前帧与可选缓存位于同一 NPU，除时间长度外各维一致，支持 FP16、BF16 和 FP32，输出按输入类型提升。

- 缓存有 Tc 帧，传入 `None` 表示 Tc 为 0。填充量为左、右、上、下、前、后六个非负整数。若左右或上下不对称，或后侧不为 0，函数返回 `None`。
- 时间维长度为 `T + max(front, Tc)`。缓存帧多于前侧填充量时保留全部缓存帧。
- `keep_cache_t <= 0` 时仅返回卷积输入。大于 0 时返回二元组 `(conv_input, cache)`，从输出尾部保留最多指定帧数，去掉空间填充。两个结果均为 `channels_last_3d`。
- 主结果和缓存均显式分配通道末置步幅，宽度为零时也保留布局。通道连续且类型一致时按行分块复制。不同布局或类型采用实际步幅寻址。

## 验证

主结果及缓存均检查布局并逐元素精确比较。覆盖无缓存、缓存跨越新旧帧、保留零帧区域和请求超长缓存。基准输入为 BF16 `[1, 64, 8, 32, 48]`，缓存两帧并生成两帧新缓存。

```bash
uv run --no-sync pytest tests -k cat_pad_channels_last_3d
uv run --no-sync python -m c2ascend_bench --op cat_pad_channels_last_3d
```

来源为 FlagOS 赛季二赛道一第 197 题。环境与测量范围见[复测指南](../verification.md#ascend)。

[昇腾实现](../../src/c2ascend_omnikernel/ops/cat_pad_channels_last_3d.py) · [参考与用例](../../validation/cat_pad_channels_last_3d.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
