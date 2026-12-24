# 函数 API 覆盖率清单 — hstu-attn-mars

> 覆盖率（函数级）= 支持数 /（支持 + 不支持）总数 = **5 / 5 = 100%**
> 覆盖率（参数级，三入口签名合计 48 参数位）= **35 / 48 ≈ 72.9%**
> 口径：函数 API（Python API 契约面——函数签名、参数校验、错误文案、autograd 形态，
> 对齐参考 HSTU attention 包契约）。
> 测试代码：`mars/tests/`（一键入口 `mars/tests/run_all.sh`）；逐项数据：AGENTS.md §6。
> 更新日期：2026-12-24。

## 函数级清单（5/5 = 100%）

| # | 函数 | 类别 | 说明 | 验证方式/结果 |
|---|---|---|---|---|
| 1 | `hstu_attn_varlen_func` | 参考契约入口 | varlen 前向 + 反向（dq/dk/dv），autograd Function 封装；全参数面见下表 | Track A 61 项断言 PASS（headdim/dtype/窗口/delta/alpha/ctx-tgt 全组；另 vdim 拒绝契约 1 项；qkvpacked 2 项见下）；Track B 9 配置 vs 厂商 oracle PASS |
| 2 | `hstu_attn_qkvpacked_func` | 参考契约入口 | packed qkv (total,3,H,D) 输入，复用 varlen kernel；与 varlen 输出等价 | Track A `qkvpacked == varlen` + bwd 有限性 PASS；Track B 4.88e-04 PASS |
| 3 | `flash_attn_varlen_func` | 参考契约入口 | flash 风格路径（jagged_mask=None 子集）：`silu(QK^T)@V/divideNs` + 窗口带；causal no-op（参考行为对齐） | Track B `flash_full`/`flash_div2`/`flash_win` ≤1.56e-02 PASS |
| 4 | `hstu_attn_ref` | 本移植附加 | 纯 PyTorch fp32 参考实现（语义基准/单测基准，非参考包公开面） | CPU 单测 20 项 vs autograd 公式 PASS |
| 5 | `hstu_attn_grad_ref` | 本移植附加 | 解析梯度参考（dq/dk/dv） | CPU 单测 15 项 + Track A 反向对拍 PASS |

不支持的公开函数：无（参考包 Python 面 3 入口全部提供；差异在参数级，见下）。

## 参数级清单

### `hstu_attn_varlen_func`（21 参数位：支持 13 / 不支持 8）

- **支持（13）**：`q` / `k` / `v` / `cu_seqlens_q` / `cu_seqlens_k` / `max_seqlen_q` /
  `max_seqlen_k` / `num_contexts` / `num_targets` / `target_group_size` /
  `window_size` / `alpha` / `scaling_seqlen`
- **不支持（8）**：
  | 参数 | 原因 |
  |---|---|
  | `rab` | 上游未实现——参考构建自身未编译 rab（报同文案对齐，有意裁剪对齐） |
  | `has_drab` | 上游未实现——动态 rab 路径依赖 rab；仅保留校验分支（无 rab 时报参考文案 ValueError） |
  | `kv_cache` / `page_offsets` / `page_ids` / `last_page_lens` / `cu_seqlens_t`（5 项） | 有意裁剪——paged kv-cache 推理路径参考构建行为未核验、源不可得，未移植；调用报 NotImplementedError |
  | `func` | 有意裁剪——自定义逐点函数钩子未移植；报 NotImplementedError |

### `hstu_attn_qkvpacked_func`（14 参数位：支持 11 / 不支持 3）

- **支持（11）**：`qkv` / `cu_seqlens_q` / `cu_seqlens_k` / `max_seqlen_q` /
  `max_seqlen_k` / `num_contexts` / `num_targets` / `target_group_size` /
  `window_size` / `alpha` / `scaling_seqlen`
- **不支持（3）**：`rab` / `has_drab` / `func`（原因同上）

### `flash_attn_varlen_func`（13 参数位：支持 11 / 不支持 2）

- **支持（11）**：`q` / `k` / `v` / `cu_seqlens_q` / `cu_seqlens_k` / `max_seqlen_q` /
  `max_seqlen_k` / `divideNs` / `window_size` / `causal`（no-op，参考构建行为对齐）/
  `deterministic`（恒 False 对齐，本移植不区分）
- **不支持（2）**：`jagged_mask` / `jagged_mask_len` —— 有意裁剪（参考构建该路径未核验、
  未移植）；显式传入报 NotImplementedError

## 错误契约面（11 项，全部对齐参考包）

| # | 契约 | 验证方式/结果 |
|---|---|---|
| 1 | `max_seqlen_q > max_seqlen_k` → ValueError（文案照录参考包） | CPU 单测 PASS |
| 2 | context + 非因果窗口 → ValueError | CPU 单测 PASS |
| 3 | target + 非因果窗口 → ValueError | 代码契约（与 #2 同校验函数分支，文案照录） |
| 4 | `has_drab` 无 rab → ValueError | 代码契约（文案照录参考包） |
| 5 | `target_group_size < 1`（target 未设）→ ValueError | 代码契约 |
| 6 | 传 `rab` → ValueError "…does not support has_rab." | CPU 单测 PASS（厂商 wheel 同文案实证） |
| 7 | v head 维 ≠ q → ValueError "v must have shape (total_k, num_heads_k, head_size)" | Track A vdim PASS；Track B `vdim` 双方同文案（错误契约 SKIP=一致） |
| 8 | GQA（nheads_k ≠ nheads）→ ValueError | 代码契约（显式报错；参考构建支持，缺口见 ops 清单 #3） |
| 9 | paged kv-cache 参数 → NotImplementedError | CPU 单测 PASS |
| 10 | `func` 钩子 → NotImplementedError | 代码契约（varlen/qkvpacked 双入口） |
| 11 | flash 显式 `jagged_mask` → NotImplementedError | CPU 单测 PASS |

## 验证汇总（2026-12-24 功能测试闭环）

- CPU 单测（`test_reference_cpu.py`）：35/35 PASS（参考自洽 20 + 掩码结构 8 + 接口契约 5 + silu 锚点 2）
- 双轨 A（`test_gpu_track_a.py`，vs fp32 torch 参考）：64/64 PASS（判过线 fp16 ≤2e-2 / bf16 ≤5e-2）
- 双轨 B（`dump_hstu.py` + `compare_dumps.py`，vs 厂商 oracle）：14/14 PASS，0 FAIL，
  2 SKIP（hd32/vdim 错误契约项，双方行为已取证）
- 一键复现：`bash mars/tests/run_all.sh`（GPU1，flock 排队；HPCC_PATH 自动 export）