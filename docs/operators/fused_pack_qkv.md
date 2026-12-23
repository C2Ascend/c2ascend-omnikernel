# fused_pack_qkv

变长注意力计算前，按有效 token 的顺序打包 Q、K、V。内核按行宽将 2 到 16 个位置分成一组，只读一次索引，按相同的行偏移搬运三路数据。每组按列分块，单块最多处理 4096 个元素。每次调用通过标准 Triton 启动接口使用当前流。

## 接口

`fused_pack_qkv(q, k, v, indices)` 返回三个形状为 `[N, H, D]` 的张量，它们各占同一块输出内存的一个连续区间。

- Q、K、V 同形 `[B, S, H, D]`，类型一致，支持 FP16、BF16 和 FP32。所有输入在同一 NPU。
- `indices` 长度为 N，类型 INT32 或 INT64。扁平下标 `b * S + s` 必须在 `[0, B*S)` 内，允许重复、乱序和空向量。
- 非连续的 Q、K、V 先转连续。内核在搬运时按原始整数宽度检查索引，非法值只访问安全行。每个执行单元单独汇总错误，返回前同步读取本次调用的状态，越界抛出 `ValueError`。即使行宽为零也检查索引范围。

## 验证

对三路输出逐元素精确比较。覆盖空序列、重复及零步幅索引、跨块尾列、带步幅的输入和未对齐的存储偏移。另测 INT64 越界和切换流后的恢复。基准为 BF16 `[2, 512, 8, 128]` 中的 768 行。昇腾专用的 `long_indices` 从 BF16 `[1,65536,8,64]` 中用 65536 个随机 INT64 索引选取行。配合 [scatter_to_padded](scatter_to_padded.md) 做往返验证时，应选择唯一的有效位置。

```bash
uv run --no-sync pytest tests -k fused_pack_qkv
uv run --no-sync python -m c2ascend_bench --op fused_pack_qkv
```

来源为 FlagOS 赛季二赛道一第 96 题。环境与测量范围见[复测指南](../verification.md#ascend)。

[昇腾实现](../../src/c2ascend_omnikernel/ops/fused_pack_qkv.py) · [参考与用例](../../validation/fused_pack_qkv.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
