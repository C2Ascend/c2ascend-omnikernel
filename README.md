# <img id="c2ascend-omnikernel" alt="C2Ascend OmniKernel" src="https://repository-images.githubusercontent.com/1508494617/a61ca450-c47a-445f-b576-137186b175cb">

[English](README.en.md) · [贡献指南](CONTRIBUTING.md) · [路线图](ROADMAP.md)

面向华为昇腾 NPU 的 **22 个扩散模型推理算子**。每个算子都提供 Triton 实现、独立的 PyTorch 参考和测试用例。无需下载模型权重，即可在 CPU 上查看参考输出，或在昇腾上验证精度、比较耗时。

这是 [C2Ascend](https://github.com/C2Ascend) 社区的首发项目。社区由 **上海国创驭算智能人工智能科技有限公司** 与 **深圳光明实验室** 联合发布。

**项目起源与初始贡献**　首批 22 个算子源于 FlagOS 开放计算全球大赛赛季二赛道一的扩散模型赛题。其中 21 个算子以项目团队的参赛实现为基础，`group_norm_silu` 则改编自 [FlagGems-sglang PR #127](https://github.com/flagos-ai/FlagGems-sglang/pull/127)。详见[逐项来源与许可](THIRD_PARTY_NOTICES.md)。

**开放协作与生态共建**　欢迎在 [Discussions](https://github.com/C2Ascend/c2ascend-omnikernel/discussions) 交流场景，在 [Issues](https://github.com/C2Ascend/c2ascend-omnikernel/issues) 提交需求和复测结果，或通过 Pull Request 改进算子、测试和文档。[维护团队](MAINTAINERS.md) 负责组织评审和版本发布。涉及设备行为的改动，合并前需核对昇腾真机复测结果。

[算子目录](#算子目录) · [CPU 试跑](#在-cpu-上查看输入与参考输出) · [昇腾复测](#在昇腾上比较精度和耗时) · [验证范围与许可](#验证范围与许可) · [反馈问题](https://github.com/C2Ascend/c2ascend-omnikernel/issues)

## 先看 Z-Image 的 QK 归一化

融合的 QKV 张量按 `[B, S, 3, H, 128]` 存储。取出 Q 后，两个相邻 token 之间仍留有 K 和 V 的空间。这个算子直接按输入步幅读取 Q，输出连续张量。示例对比同一片数据的原始视图和连续副本。

安装 [uv](https://docs.astral.sh/uv/) 后，获取示例和测试所需的完整源码。CPU 和昇腾请使用独立的工作目录，避免 CPU 版 PyTorch 覆盖昇腾环境。

```sh
git clone https://github.com/C2Ascend/c2ascend-omnikernel.git
cd c2ascend-omnikernel
```

### 在 CPU 上查看输入与参考输出

```sh
uv sync --locked --group cpu
uv run --no-sync python examples/demo.py --reference-only
uv run --no-sync pytest -q -m "not npu"
```

观察两次打印的 `stride`。演示中 Q 切片的 token 步幅为 3072，连续副本为 1024，形状都是 `[1, 257, 8, 128]`。此模式只执行 PyTorch 参考。

### 在昇腾上比较精度和耗时

按[环境说明](docs/verification.md#ascend)准备相互匹配的 CANN、PyTorch、torch_npu 和昇腾 Triton 环境。使用独立的 NPU 环境，保留设备软件栈。

```sh
uv run --no-sync python examples/demo.py --op zimage_qk_rmsnorm
uv run --no-sync pytest -q tests -m npu -k zimage_qk_rmsnorm --require-npu
uv run --no-sync python -m c2ascend_bench --op zimage_qk_rmsnorm --output runs/zimage.json
```

演示比较同机参考、直接读取切片和先复制再计算的耗时。基准使用更大的输入，保存逐次样本。两者都在首次调用和每轮最后一次采样后核对结果。严格测试要求选中的设备测试全部执行并通过。

### 在 Python 中使用

```python
import torch
import torch_npu
from c2ascend_omnikernel.ops.zimage_qk_rmsnorm import zimage_qk_rmsnorm

torch.npu.set_device(0)
torch.manual_seed(42)
qkv = torch.randn(1, 257, 3, 8, 128, device="npu:0", dtype=torch.bfloat16)
weight = torch.ones(128, device=qkv.device, dtype=qkv.dtype)
q = qkv[:, :, 0]
y = zimage_qk_rmsnorm(q, weight, 1e-6)
assert y.shape == q.shape and y.is_contiguous()
```

## 算子目录

算子选自 [FlagOS 开放计算全球大赛赛季二赛道一](https://flagos.io/race-detail-season2?id=782kzq4m) 的 `diffusion` 模块。

点击算子名查看参数、返回类型、精度要求和适用限制。每个模块导出同名函数，按需导入。索引中的编号为 FlagOS 题号。

| 场景 | 算子 | 计算与布局 |
| --- | --- | --- |
| 时间与位置 | [209 timestep_embedding](docs/operators/timestep_embedding.md) | 扩散时间步的正弦与余弦嵌入 |
| | [35 rotary_embedding](docs/operators/rotary_embedding.md) | 旋转相邻偶奇坐标 |
| | [99 ltx2_split_rotary](docs/operators/ltx2_split_rotary.md) | LTX-2 逐头半区旋转 |
| QK 归一化 | [177 zimage_qk_rmsnorm](docs/operators/zimage_qk_rmsnorm.md) | 直接读取 Z-Image 的 QKV 切片 |
| | [128 fused_qk_inv_rms](docs/operators/fused_qk_inv_rms.md) | 同时计算每个 token 的 Q、K 逆均方根 |
| | [134 qk_head_layernorm](docs/operators/qk_head_layernorm.md) | Q、K 逐头无仿射 LayerNorm |
| 序列布局 | [96 fused_pack_qkv](docs/operators/fused_pack_qkv.md) | 根据有效位置同时打包 Q、K、V |
| | [139 scatter_to_padded](docs/operators/scatter_to_padded.md) | 恢复填充序列并将无效位置写零 |
| | [132 pack_qkv_destination_major](docs/operators/pack_qkv_destination_major.md) | 按目标设备重排 QKV，依赖 CANN 扩展 |
| 调制与残差 | [83 indexed_scale_shift](docs/operators/indexed_scale_shift.md) | 按行选取 AdaLN 参数 |
| | [73 residual_gate_add](docs/operators/residual_gate_add.md) | LTX-2 门控残差 |
| | [129 layernorm_modulate](docs/operators/layernorm_modulate.md) | LayerNorm 与按样本调制 |
| | [130 layernorm_scale_shift_gate_select01](docs/operators/layernorm_scale_shift_gate_select01.md) | 逐 token 选择调制参数与门控向量 |
| | [131 one_pass_rms_norm](docs/operators/one_pass_rms_norm.md) | 单趟 RMSNorm |
| | [135 rmsnorm_scale](docs/operators/rmsnorm_scale.md) | RMSNorm 和分组行广播缩放 |
| | [136 rmsnorm_scale_shift](docs/operators/rmsnorm_scale_shift.md) | 加权 RMSNorm 与 BF16 调制 |
| | [137 rmsnorm_tanh_residual](docs/operators/rmsnorm_tanh_residual.md) | tanh 门控与残差更新 |
| | [138 scale_residual_rmsnorm_scale_shift](docs/operators/scale_residual_rmsnorm_scale_shift.md) | 同时返回调制值与更新后的残差 |
| U-Net 与 VAE | [72 group_norm_silu](docs/operators/group_norm_silu.md) | 组归一化与 SiLU |
| | [144 causal_conv3d_cat_pad](docs/operators/causal_conv3d_cat_pad.md) | 拼接历史帧、补零并返回连续输入 |
| | [197 cat_pad_channels_last_3d](docs/operators/cat_pad_channels_last_3d.md) | WAN VAE 通道末置布局和可选缓存 |
| | [211 wan_rmsnorm_silu](docs/operators/wan_rmsnorm_silu.md) | WAN VAE 通道归一化与激活 |

## 验证范围与许可

**开发版 0.1.0.dev1**　此前的[验证版本](https://github.com/C2Ascend/c2ascend-omnikernel/tree/f0d87b813df0c5f2002db76d317c94c22c2a8190)在 Ascend 910B2 上做过单卡验证。当前新增的严格验收和逐轮检查尚待真机复测。设备环境、精度规则和计时方法见[复测指南](docs/verification.md#ascend)。#96 的索引检查需要同步，#144 的小幅面输入也可能慢于 PyTorch。单个算子的结果不能推算模型加速比。

**许可说明**　项目自有代码和文档采用 [Apache-2.0](LICENSE)。第三方材料的来源、版权和适用许可见[来源与第三方声明](THIRD_PARTY_NOTICES.md)。该许可不授予使用联合发布方商标或标识的权利。

wheel 包含算子、许可证和第三方声明。示例、测试及计时工具随源码包提供。

## 复测与贡献

欢迎提交 [Issue](https://github.com/C2Ascend/c2ascend-omnikernel/issues/new/choose) 或 Pull Request。特别欢迎分享 #96 QKV 打包和 #144 视频帧补零在不同输入下的同机对比。

- [复测指南](docs/verification.md)说明环境隔离、精度规则、计时边界和复测记录。
- [贡献指南](CONTRIBUTING.md)说明问题报告和变更检查。
- [来源与第三方声明](THIRD_PARTY_NOTICES.md)列出每个算子采用的原始版本和适用声明。
