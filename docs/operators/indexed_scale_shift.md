# 按行选择的 AdaLN 调制

`indexed_scale_shift(x, shift, scale, indices)` 从多组偏移和缩放参数中为每行选择一组。归一化由上游完成，本函数只做调制。

## 接口与计算

- `x[R,D]`、`shift[V,D]` 和 `scale[V,D]` 为 BF16。行数为 `R`，隐藏维为 `D`，参数表有 `V` 组。各张量可以有不同步幅，所有输入在同一昇腾 NPU 上。
- `indices[R]` 为 INT32 或 INT64。允许重复，支持从末尾计数的负索引。每项必须满足 `-V <= i < V`，否则抛出 `IndexError`。设备端在访问参数表前检查原始索引，合法负数按表长归一化，非法值改用安全行，调用结束前同步回读各执行单元的错误标志。
- 每行先把 `1 + scale[i]` 舍入为 BF16，再乘输入并再次舍入为 BF16，最后加上 `shift[i]`。输出为新的连续 BF16 矩阵 `[R,D]`。

内核按列块读取索引和两张参数表，省去完整的逐行参数副本。每个块最多处理 1024 列。索引通过范围检查后再转为 INT32。各张量的最大元素偏移量须能用有符号 32 位整数表示。

## 复测

测试覆盖 1025 列的尾块、重复和负索引、两种索引宽度、非连续布局、空输入、超出 32 位范围的索引与错误恢复。基准输入为 `[1024,3072]`，参数表有 4 组。BF16 的绝对及相对容差均为 0.015。环境与测量范围见[复测指南](../verification.md#ascend)。

```sh
uv run --no-sync pytest tests -k indexed_scale_shift
uv run --no-sync python -m c2ascend_bench --op indexed_scale_shift
```

[昇腾实现](../../src/c2ascend_omnikernel/ops/indexed_scale_shift.py) · [参考与用例](../../validation/indexed_scale_shift.py) · [FlagOS 第 83 题来源](../../THIRD_PARTY_NOTICES.md)
