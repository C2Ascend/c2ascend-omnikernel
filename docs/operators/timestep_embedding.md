# 扩散时间步的正弦嵌入

`timestep_embedding(t, dim, flip_sin_to_cos, downscale_freq_shift, scale, max_period)` 将每个去噪时间步转换为多频率的正弦和余弦特征。

## 接口与计算

- 输入 `t[B]` 在昇腾 NPU 上，支持 FP32、FP16 或 BF16。输出为 FP32 矩阵 `[B,dim]`。
- `dim` 为正偶数。记 `h = dim / 2`，要求 `downscale_freq_shift != h`，`max_period > 0`。频率参数与缩放因子必须有限。
- 第 `i` 个频率为 `exp(-log(max_period) * i / (h - downscale_freq_shift))`，其中 `0 <= i < h`。角度为时间步与 `scale`、频率的乘积。
- `flip_sin_to_cos=False` 时前半区放正弦，后半区放余弦。传入 `True` 则交换两个半区。

同一程序按频率分块，复用时间步和角度，直接写入输出的两个半区。输入支持带步幅的一维切片。

## 复测

测试覆盖时间步零值和小数值、两种输出顺序、非连续输入、频率尾块和非法分母。基准测量 32 个时间步、1536 维输出。考虑三角函数对角度误差的敏感性，FP32 绝对容差为 0.0005，相对容差为 0.0001。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k timestep_embedding
uv run --no-sync python -m c2ascend_bench --op timestep_embedding
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/timestep_embedding.py) · [参考与用例](../../validation/timestep_embedding.py) · [FlagOS 第 209 题来源](../../THIRD_PARTY_NOTICES.md)
