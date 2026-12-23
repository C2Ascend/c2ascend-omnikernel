# pack_qkv_destination_major

为 Ulysses 序列并行准备目标设备优先的 QKV 布局。每个目标设备的头按序打包到一个连续区间，每个头内依次存放完整的 Q、K、V 向量。该算子只重排本地数据，不发起集合通信。

## 接口

`pack_qkv_destination_major(q, k, v, world_size, out)` 的输入均为 `[R, H, D]`，输出形状为 `[P, R, H/P, 3*D]`。

- P 为 `world_size`，须为 H 的正因数。输入在同一 NPU，具有相同类型和单位末维步幅，支持 FP16、BF16 和 FP32。
- `out=None` 时分配结果。传入的 `out` 须连续且与结果形状、设备和类型一致，函数返回该对象。若输出区间与输入重叠，先写入临时缓冲区，完成重排后再拷回。
- 常规路径在完整块上省去掩码，行、头和列的尾块按真实范围处理。单头直接按行重排，多头大块对齐输入可合并相邻元素搬运。某些连续 BF16 输入会使用 CANN 切片指令。该模块要求 Triton 的 `triton.language.extra.cann.extension` 提供 `insert_slice`、`extract_slice`，缺少时导入本模块会报错。

## 验证

用 PyTorch 分头换轴再拼接作为基线，按元素精确比较。覆盖头数整除、非连续行、跨头切片、偏移输出、输出复用和空输入。`reuse` 为参考与算子分别预分配独立的输出。基准形状为 BF16 `[1024, 16, 128]`，P 为 4。仅在目标 NPU 上生成的 `cann_slice` 用例将行数增至 8192，触发大块 CANN 分支。`singleton_stride` 检查单头维步幅为 1 的连续输入。

```bash
uv run --no-sync pytest tests -k pack_qkv_destination_major
uv run --no-sync python -m c2ascend_bench --op pack_qkv_destination_major
uv run --no-sync python -m c2ascend_bench --op pack_qkv_destination_major --case cann_slice
```

来源为 FlagOS 赛季二赛道一第 132 题。环境与测量范围见[复测指南](../verification.md#ascend)。

[昇腾实现](../../src/c2ascend_omnikernel/ops/pack_qkv_destination_major.py) · [参考与用例](../../validation/pack_qkv_destination_major.py) · [来源与第三方声明](../../THIRD_PARTY_NOTICES.md)
