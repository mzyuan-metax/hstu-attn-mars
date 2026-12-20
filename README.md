# hstu-attn-mars

## 概述

HSTU（Hierarchical Sequential Transduction Unit）注意力是面向生成式推荐系统的高性能注意力内核：以逐点（pointwise）SiLU 激活替代 softmax、无行归一化，支持推荐序列特有的 context/target 结构掩码、滑动窗口/因果掩码与变长（jagged/varlen）批处理，并带完整反向传播。本仓将该算子移植到 Mars HTHPCC 栈：API 契约对齐参考 HSTU attention 包，内核以 hcTriton 重写为 varlen 前向/后向 Triton kernel（纯 Python 包，无 native extension）。

> 上游源（语义参照）：[facebookresearch/generative-recommenders](https://github.com/facebookresearch/generative-recommenders)（Apache-2.0）。
> **Mars 版本**：`hstu_attn1.0-hpcc3.10.2.6`——本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `hstu_attn_varlen_func` / `hstu_attn_qkvpacked_func`：变长前向 + 反向（dq/dk/dv），autograd 集成
- 数据类型：FP16、BF16；head dim：32 / 64 / 128 / 256（value 维须与 query 维一致，对齐参考构建）
- 掩码：全注意力（`(-1,-1)`）、因果（`(-1,0)`）、滑动窗口局部（left/right）、仅对角（`(0,0)`）
- delta_q（`seqlen_q <= seqlen_k`，query 末位对齐 key 序列）
- context/target 结构掩码：`num_contexts` / `num_targets` / `target_group_size`（context 块内双向、target 组内因果）
- `alpha`（QK^T 缩放）、`scaling_seqlen`（输出缩放，默认 max_seqlen_q）
- 反向为确定性实现（tile 所有权划分，无原子累加）

**不支持 / 已知限制**：
- rab / drab（相对注意力偏置）：参考构建同样未编译该特性（报错行为对齐），本移植不提供
- paged kv-cache 推理路径（`kv_cache`/`page_offsets`/`page_ids`/`last_page_lens`/`cu_seqlens_t`）：调用报 NotImplementedError
- grouped-query attention（nheads_k < nheads）：不支持（显式报错；参考构建支持，见 AGENTS.md 已知限制）
- 显式 `jagged_mask` 的 flash 路径：不支持
- `flash_attn_varlen_func`（jagged_mask=None 路径）：`out = silu(QK^T) @ V / divideNs` + 窗口带掩码；
  `causal` 参数在该路径为 no-op（对齐参考构建行为）；显式 `jagged_mask` 不支持
- FP8/HSTU-3 线：本世代 Mars GPU 无 FP8 硬件支持，不在移植范围
- 自定义逐点函数钩子 `func`：不支持

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0 | varlen fwd/bwd、fp16/bf16、全部窗口/context-target 掩码、hcTriton 后端 |

## 编译

前置条件：Python ≥ 3.10 + setuptools（纯 Python 包，无需 GPU 与 CUDA 工具链）；运行需 Mars 版 torch 与 hcTriton。

```bash
python3 setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python3 tests/test_reference_cpu.py     # CPU：参考语义/掩码结构/接口校验
python3 tests/test_gpu_track_a.py       # GPU：kernel vs fp32 torch 参考（前向/反向全配置）
```

测试条件：Mars GPU；fp16 判过线 max|diff| ≤ 2e-2、bf16 ≤ 5e-2（vs fp32 参考）；逐项数据在 [AGENTS.md](AGENTS.md)。

## 运行

```bash
pip install hstu_attn-1.0+hstu_attn1.0-hpcc3.10.2.6-py3-none-any.whl
python3 -c "
import torch, hstu_attn
q = torch.randn(64, 4, 64, dtype=torch.float16, device='cuda')
k = torch.randn(64, 4, 64, dtype=torch.float16, device='cuda')
v = torch.randn(64, 4, 64, dtype=torch.float16, device='cuda')
cu = torch.tensor([0, 64], dtype=torch.int32, device='cuda')
out = hstu_attn.hstu_attn_varlen_func(q, k, v, cu, cu, 64, 64, window_size=(-1, 0))
print(out.shape)
"
```

- Demo 案例：上述单序列因果注意力调用；变长/context-target 示例见 `tests/test_gpu_track_a.py`
- 模型：生成式推荐 HSTU 序列编码器的注意力层（算子级，不含完整推荐管线）
- 算子性能：见 [AGENTS.md](AGENTS.md) 验证状态节

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作：

```bibtex
@inproceedings{zhai2024hstu,
  title={Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations},
  author={Zhai, Jiaqi and others},
  booktitle={International Conference on Machine Learning},
  year={2024}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.