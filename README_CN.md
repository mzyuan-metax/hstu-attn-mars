# hstu-attn-mars

[English](README.md)

## 1. 概述

HSTU（Hierarchical Sequential Transduction Unit）注意力是面向生成式推荐系统的高性能注意力内核，带完整反向传播。核心特点：
1. 以逐点（pointwise）SiLU 激活聚合替代 softmax、无行归一化。
2. 推荐序列特有掩码：context/target 结构掩码、滑动窗口/因果掩码、仅对角窗口。
3. 变长（jagged/varlen）批处理。

本仓将该算子移植到 Mars HTHPCC 栈：
1. 参考 HSTU attention 包为预编译 native wheel、内核源不可得——本移植保留其 **Python API 契约**（函数签名、参数校验、错误文案、autograd 形态）。
2. 内核以 **hcTriton 重写**为 varlen 前向/后向 Triton kernel——纯 Python 包（`py3-none-any`），无 native extension。
3. 语义经厂商参考 wheel 实证反推，双轨验证（vs fp32 torch 参考 + vs 厂商参考 oracle）。

> 上游源（语义参照）：[facebookresearch/generative-recommenders](https://github.com/facebookresearch/generative-recommenders)（Apache-2.0）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` / `1.0` | 1.0 | varlen fwd/bwd、fp16/bf16、全部窗口/context-target 掩码、hcTriton 后端 |

> 版本线与发布标识：见 tags 与 [AGENTS.md](AGENTS.md)；本节只记上游版本。

## 2. 特性

**支持**：
1. `hstu_attn_varlen_func` / `hstu_attn_qkvpacked_func`：变长前向 + 反向（dq/dk/dv），autograd 集成。
2. 数据类型：FP16、BF16；head dim：32 / 64 / 128 / 256（value 维须与 query 维一致，对齐参考构建）。
3. 掩码：全注意力（`(-1,-1)`）、因果（`(-1,0)`）、滑动窗口局部（left/right）、仅对角（`(0,0)`）。
4. delta_q（`seqlen_q <= seqlen_k`，query 末位对齐 key 序列）。
5. context/target 结构掩码：`num_contexts` / `num_targets` / `target_group_size`（context 块内双向、target 组内因果）。
6. `alpha`（QK^T 缩放）与 `scaling_seqlen`（输出缩放，默认 `max_seqlen_q`）。
7. 反向为确定性实现（tile 所有权划分，无原子累加）。

**不支持 / 已知限制**（逐条原因见 `mars/reports/` 清单与 [AGENTS.md](AGENTS.md)）：
1. rab / drab（相对注意力偏置）：参考构建同样未编译该特性（报错行为对齐），本移植不提供。
2. paged kv-cache 推理路径（`kv_cache`/`page_offsets`/`page_ids`/`last_page_lens`/`cu_seqlens_t`）：调用报 NotImplementedError。
3. grouped-query attention（nheads_k < nheads）：不支持（显式报错；参考构建支持，见 AGENTS.md 已知限制）。
4. 显式 `jagged_mask` 的 flash 路径：不支持。
5. `flash_attn_varlen_func`（jagged_mask=None 路径）：`out = silu(QK^T) @ V / divideNs` + 窗口带掩码；`causal` 参数在该路径为 no-op（对齐参考构建行为）。
6. FP8 / HSTU-3 线：本世代 Mars GPU 无 FP8 硬件支持，不在移植范围。
7. 自定义逐点函数钩子 `func`：不支持。

## 3. 功能

**核心功能**：
1. 生成式推荐 HSTU 序列编码器的注意力层（算子级）：varlen/jagged 批处理前向与反向、context/target 结构掩码、滑动窗口/因果/对角掩码、pointwise silu 聚合（无 softmax）。
2. 使用场景：训练与常规（非分页）推理；训练侧 autograd 全集成，反向确定性（逐位可复现）。

**测试覆盖情况**（本项目涉及类别：算子、函数 API；清单见 `mars/reports/`，一键复现入口 `mars/tests/run_all.sh`，逐项数据在 [AGENTS.md](AGENTS.md)）：

| 覆盖类别 | 结论 | 清单 |
|---|---|---|
| 算子 | 支持 16/23（69.6%）；双轨 A（vs fp32 torch 参考）64/64 用例通过；双轨 B（vs 厂商参考 oracle）14/14 通过（另 2 项错误契约一致 SKIP） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 函数级 5/5（100%）；参数级 35/48（72.9%）；错误契约 11/11 对齐 | [api-coverage.md](mars/reports/api-coverage.md) |

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机上对 hstu-attn-mars 做功能测试：
1. 检测环境：/opt/hpcc 在位、ht-smi 确认目标 GPU 空闲、HPCC_PATH=/opt/hpcc；
2. 编译：python3 setup.py bdist_wheel -d dist（纯 Python，无设备编译链）；
3. 安装：pip install --no-index --no-deps dist/hstu_attn-*.whl；
4. 测试：flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
   （CPU 单测 + GPU 双轨 A vs fp32 参考 + 双轨 B vs 厂商 oracle）；
5. 收尾：ht-smi 确认 Process 段无残留。
```

## 5. 编译

```bash
python3 setup.py bdist_wheel -d dist
```

> 前置条件：Python ≥ 3.10 + setuptools（纯 Python 包，构建无需 GPU 与 CUDA 工具链）；运行需 Mars 版 torch 与 hcTriton。完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)；依赖见第 8 节。

## 6. 验证

```bash
python3 mars/tests/test_reference_cpu.py     # CPU：参考语义/掩码结构/接口校验
python3 mars/tests/test_gpu_track_a.py       # GPU：kernel vs fp32 torch 参考（前向/反向全配置）
bash mars/tests/run_all.sh                   # 一键：CPU + 双轨 A + 双轨 B（厂商 oracle 在位时）
```

> 测试条件：Mars GPU；fp16 判过线 max|diff| ≤ 2e-2、bf16 ≤ 5e-2（vs fp32 参考）；逐项数据在 [AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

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

1. Demo 案例：上述单序列因果注意力调用；变长/context-target 示例见 `mars/tests/test_gpu_track_a.py`。
2. 模型：生成式推荐 HSTU 序列编码器的注意力层（算子级，不含完整推荐管线）。
3. 算子性能：基线与优化台账见 [mars/PERF.md](mars/PERF.md) 与 [AGENTS.md](AGENTS.md) 验证状态节。

## 8. Requirements

**硬件**：Mars GPU。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（含 /opt/hpcc 工具链，hcTriton JIT 所需；确切构建版本见 [AGENTS.md](AGENTS.md)）。

**关键依赖**（精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)，安装脚本 [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)，离线感知）：

| 依赖 | 版本 |
|---|---|
| torch（Mars 构建） | 2.13.1 |
| triton（hcTriton） | 3.6.0 |

## 9. Release 情况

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

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.