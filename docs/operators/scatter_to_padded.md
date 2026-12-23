# scatter_to_padded

将变长注意力结果恢复到补齐后的序列布局。每个目标位置从反向索引确定源行，填充位置显式写零。

## 接口

`scatter_to_padded(out_unpad, inv_indices, batch_size, seqlen)` 将 `[N, H, D]` 转为连续的 `[B, S, H, D]`。B 和 S 分别对应 `batch_size` 和 `seqlen`，均为非负整数。

- `out_unpad` 支持 FP16、BF16 和 FP32。反向索引在同一 NPU，形状为 `[B*S]`，类型为 INT32 或 INT64。
- 在扁平位置 p 写入 `out_unpad[inv_indices[p]]`。索引为 −1 时写零，其余索引必须是有效源行。检查索引范围会触发设备同步。
- 对紧密存储的大批量行，内核一次展开四行。其余情况按实际步幅读取，无需先整理连续副本。

## 验证

逐元素精确比较所有输出，单独覆盖全部填充、重复引用、非连续行和空序列。基准将 BF16 的 769 个有效 token 恢复为两个长度 512 的序列，每个 token 有 8 个头、每头 128 维。

```bash
uv run --no-sync pytest tests -k scatter_to_padded
uv run --no-sync python -m c2ascend_bench --op scatter_to_padded
```

来源为 FlagOS 赛季二赛道一第 139 题。环境与测量范围见[复测指南](../verification.md#ascend)。

[昇腾实现](../../src/c2ascend_omnikernel/ops/scatter_to_padded.py) · [参考与用例](../../validation/scatter_to_padded.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
