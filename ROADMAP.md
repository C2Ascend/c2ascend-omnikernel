# 社区路线图

欢迎在 [Issues](https://github.com/C2Ascend/c2ascend-omnikernel/issues/new/choose) 分享复测结果或讨论新的输入场景。

## 首个正式版本前

- 对固定提交独立检出，在昇腾上运行严格设备测试，复核 22 项默认输入的正确性、布局和耗时。
- 公开去除设备标识的[复测记录](docs/verification.md#结果复核)，保留慢于同机参考的输入。用 Z-Image 展示直接读切片和先复制再计算的区别。

## 优先征集的优化

| 算子 | 希望比较的输入 | 保留的行为 |
| --- | --- | --- |
| [#96 QKV 打包](docs/operators/fused_pack_qkv.md) | 短索引、长索引与不同行宽 | 越界异常、重复索引和多流切换 |
| [#144 视频帧补零](docs/operators/causal_conv3d_cat_pad.md) | 小幅面、非连续输入和不同缓存长度 | 拼接顺序、补零和连续输出 |

## 兼容性

按设备型号和软件版本分别记录结果。新增输入时，请附最小复现、PyTorch 参考和边界用例，具体要求见[贡献指南](CONTRIBUTING.md)。
