# 来源与第三方声明

本项目整理了 [FlagOS 开放计算全球大赛赛季二赛道一](https://flagos.io/race-detail-season2?id=782kzq4m) 的扩散模型算子。接口与精度要求源于 SGLang 推理算子赛题。下表按实际采用的昇腾源文件定位，哈希为改编前文件 SHA-256 的前 12 位。项目不分发参赛压缩包、平台回执或其他芯片的实现。

| 题号 | 模块 | 改编来源 | SHA-256 前缀 |
| ---: | --- | --- | --- |
| 35 | `rotary_embedding` | 团队提交 | `70fd2f72b22e` |
| 72 | `group_norm_silu` | [FlagGems-sglang PR #127](https://github.com/flagos-ai/FlagGems-sglang/pull/127) | `5382942a96d8` |
| 73 | `residual_gate_add` | 团队提交 | `4fbc017c5aae` |
| 83 | `indexed_scale_shift` | 团队提交 | `a2ef45dd4559` |
| 96 | `fused_pack_qkv` | 团队提交 | `9daf9d83ebd2` |
| 99 | `ltx2_split_rotary` | 团队提交 | `367c18a1c6ed` |
| 128 | `fused_qk_inv_rms` | 团队提交 | `6272ddf0da70` |
| 129 | `layernorm_modulate` | 团队提交 | `317e7bd8de38` |
| 130 | `layernorm_scale_shift_gate_select01` | 团队提交 | `5b532b3a3099` |
| 131 | `one_pass_rms_norm` | 团队提交 | `bf1c7e387439` |
| 132 | `pack_qkv_destination_major` | 团队提交 | `8fdcb7447950` |
| 134 | `qk_head_layernorm` | 团队提交 | `910ad73a9567` |
| 135 | `rmsnorm_scale` | 团队提交 | `05384148e8c7` |
| 136 | `rmsnorm_scale_shift` | 团队提交 | `e526fbc68340` |
| 137 | `rmsnorm_tanh_residual` | 团队提交 | `c58cad60b45c` |
| 138 | `scale_residual_rmsnorm_scale_shift` | 团队提交 | `b8af06d05265` |
| 139 | `scatter_to_padded` | 团队提交 | `92269f40658b` |
| 144 | `causal_conv3d_cat_pad` | 团队提交 | `82bef77359ae` |
| 177 | `zimage_qk_rmsnorm` | 团队提交 | `dc8527d43280` |
| 197 | `cat_pad_channels_last_3d` | 团队提交 | `b2531c0aafb4` |
| 209 | `timestep_embedding` | 团队提交 | `e107993a677b` |
| 211 | `wan_rmsnorm_silu` | 团队提交 | `0a2f65faaaec` |

## 改编和发布范围

- 本项目将昇腾实现按模块独立导入，补充输入约束、边界处理、参考用例、复测工具和文档。各模块的具体行为见同名算子说明。
- 本开发版对 #99 的时间分块、#83 和 #96 的索引检查、#132 的搬运分块、#135 的宽行归约、#144 和 #197 的布局处理作了调整。#197 和 #211 的验证输入改用昇腾支持的布局构造方式。上表哈希仍指向改编前的底稿。
- `group_norm_silu` 取自 FlagGems-sglang PR #127 的 Ascend 版本，沿用标准 Triton 启动方式，保留原版权和 Apache-2.0 许可头。原版权声明为 **Copyright 2026, The FlagOS Contributors.** 许可文本附后。
- PyTorch、torch_npu、Triton 与 CANN 由运行环境提供，遵循各自的许可及使用条款。模型名称用于说明计算场景。
- 除第 72 题取自所列 PR 外，其余 21 份底稿均为本项目团队的参赛实现。项目自有代码和文档采用 Apache-2.0。第三方材料保留各自的版权和适用条款。下附 Apache-2.0 全文。

## Apache License 2.0

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
