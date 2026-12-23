# RMSNorm 与连续行分组缩放

同一个缩放向量可以作用在连续的多行上。例如 6 行输入配 2 行缩放向量时，前 3 行使用第一个向量，后 3 行使用第二个。

```python
from c2ascend_omnikernel.ops.rmsnorm_scale import rmsnorm_scale

y = rmsnorm_scale(x, weight, scale, 1e-6)
```

## 接口与计算

- 同一昇腾 NPU 上的 BF16 张量 `x[...,D]`、连续 `weight[D]` 和 `scale[...,D]`，其中 `1 ≤ D ≤ 8192`。前导维展平后必须有固定行步幅。缩放行数须为正且整除输入行数。
- 不满足这些条件时返回 `None`。非正或非有限的 `eps` 引发 `ValueError`。
- RMSNorm 用 FP32 归约，归一化结果先转为 BF16，乘权重后再按 BF16 舍入，最后乘对应的缩放向量。输出为与输入同形的 BF16 张量。

内核按行号直接寻址缩放参数，省去复制展开。超过 4096 维时，以 512 列为一块，编译期用整数向上取整计算块数。先计算每块平方和，再合并各块统计量并缩放。

## 复测

基准使用 `x[1024,2048]` 和 `scale[2,2048]`。另测单行、非连续步幅、1536 维分块、4096 维分派边界、4097 维非连续尾块，以及 4608 和 8192 维两阶段归约。绝对及相对容差均为 0.02。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k rmsnorm_scale
uv run --no-sync python -m c2ascend_bench --op rmsnorm_scale
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/rmsnorm_scale.py) · [参考与用例](../../validation/rmsnorm_scale.py) · [FlagOS 第 135 题来源](../../THIRD_PARTY_NOTICES.md)
