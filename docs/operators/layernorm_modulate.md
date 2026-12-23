# LayerNorm 与逐样本调制

在扩散 Transformer 中，条件向量为每个样本提供一组缩放量和偏移量。该算子将调制直接施加在无仿射参数的 LayerNorm 输出上。

```python
from c2ascend_omnikernel.ops.layernorm_modulate import layernorm_modulate

y = layernorm_modulate(x, scale, shift, 1e-5)
```

## 接口与计算

- 在同一昇腾 NPU 上传入 `x[B,S,D]`、`scale[B,D]` 和 `shift[B,D]`。以 BF16 为主要验证类型，三个张量的类型须相同，`D > 0` 且 `eps` 为有限正数。
- 对每个 token 按最后一维算均值和有偏方差，归一化后计算 `y = norm * (1 + scale) + shift`。调制参数沿序列维共享。
- 统计量和调制都保留 FP32 精度，只在写出时转换到输入类型。输出形状与 `x` 相同。

内核按样本分组，复用调制向量。对 2240 维的长序列，将一行拆成宽块与多个窄块联合归约，减少填充。非连续的 BF16 输入会先转为连续布局，计时包含该开销。

## 复测

基准输入为 BF16 的 `[1,1024,2240]`。另测常量行、191 维尾块和非连续切片。常量行的输出应等于广播后的 `shift`。绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k layernorm_modulate
uv run --no-sync python -m c2ascend_bench --op layernorm_modulate
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/layernorm_modulate.py) · [参考与用例](../../validation/layernorm_modulate.py) · [FlagOS 第 129 题来源](../../THIRD_PARTY_NOTICES.md)
