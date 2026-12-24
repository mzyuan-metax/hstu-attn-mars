# 算子覆盖率清单 — hstu-attn-mars

> 覆盖率 = 支持数 /（支持 + 不支持）总数 = **16 / 23 ≈ 69.6%**
> 口径：算子（hcTriton varlen 前向/后向 kernel 及其功能面）。
> 测试代码：`mars/tests/`（一键入口 `mars/tests/run_all.sh`）；
> 逐项数据与方法：AGENTS.md §6；取证背景：AGENTS.md §5。
> 更新日期：2026-12-24（功能测试闭环复跑：Track A 64/64、Track B 14/14 PASS + 2 错误契约 SKIP）。

内核实体（3 个 hcTriton kernel + 2 个掩码 helper）：

| 内核 | 职责 |
|---|---|
| `_hstu_fwd_kernel` | varlen 前向：S=alpha·QK^T → silu → 掩码 → /scaling_seqlen → @V（fp32 累加） |
| `_hstu_bwd_dq_kernel` | 反向 dq（q-tile 所有权划分，确定性，无原子累加） |
| `_hstu_bwd_dkdv_kernel` | 反向 dk/dv（k-tile 所有权划分，确定性） |
| `_hstu_window_mask` / `_hstu_ctx_tgt_mask` | 窗口带 / context-target 结构掩码（kernel 内联） |

## 支持清单（16）

| # | 算子功能 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | varlen 前向 — 全注意力 `(-1,-1)` | 无掩码全聚合 | Track A `full` fwd+bwd PASS；Track B `full` vs 厂商 oracle 1.95e-03 |
| 2 | varlen 前向 — 因果 `(-1,0)` | 末位对齐因果（delta 语义） | Track A 默认路径全组 PASS；Track B `basic` 9.77e-04 |
| 3 | varlen 前向 — 局部/滑动窗口 `(left,right)` | 含对称窗 `(2,2)` | Track A `local(8,0)`/`local(2,2)` PASS；Track B `window`/`window_sym` ≤1.95e-03 |
| 4 | varlen 前向 — 仅对角 `(0,0)` | 行内仅自身 key | Track A `diag(0,0)` PASS |
| 5 | varlen 前向 — delta_q（seqlen_q < seqlen_k） | query 末位对齐 key 序列 | Track A `delta-2x`/`delta-local` PASS；Track B `basic`/`delta_ctx` ≤3.81e-06 |
| 6 | varlen 前向 — context/target 结构掩码（方形） | context 块双向、target 组内因果（tgs 分档） | Track A `ctx-tgt-g1/g2` fwd+bwd PASS；Track B `ctx_tgt` 1.91e-06、`ctx_tgt_g2` 1.95e-03 |
| 7 | varlen 前向 — delta_q + context/target 组合 | delta 模式下 target 末位对齐因果、分组不生效（厂商实证语义） | Track B `delta_ctx` 3.81e-06（近位级一致） |
| 8 | varlen 前向 — alpha（QK^T 缩放） | 链式因子传递正确 | Track A `alpha0.5` fwd+bwd PASS；Track B `alpha` 9.77e-04 |
| 9 | varlen 前向 — scaling_seqlen 输出缩放 | 默认 max_seqlen_q，除法在 mask 后 @V 前 | Track A 全组（默认路径）+ CPU silu 公式锚点 PASS |
| 10 | varlen 反向 — dq | 解析梯度，确定性 | Track A 各配置组 dq PASS（容差 max(2e-2, 5%·\|ref\|)） |
| 11 | varlen 反向 — dk/dv | 解析梯度，确定性 | Track A 各配置组 dk/dv PASS；Track B dq/dk/dv 全组 PASS |
| 12 | flash 路径前向（jagged_mask=None） | `silu(QK^T)@V/divideNs` + 窗口带；causal 为 no-op（参考行为） | Track B `flash_full`/`flash_div2`/`flash_win` ≤1.56e-02（flash_full absmax 140 → 相对 ~1.1e-4） |
| 13 | flash 路径反向 | 同前向公式解析梯度 | Track B flash 组 dq/dk/dv PASS |
| 14 | qkvpacked 前向/反向 | packed (total,3,H,D) 复用 varlen kernel | Track A `qkvpacked == varlen` + bwd 有限性 PASS；Track B `qkvpacked` 4.88e-04 |
| 15 | 数据类型 fp16 / bf16 | silu 全程 fp32，tl.dot 输入回转低精度、fp32 累加 | Track A dtype 组 8/8；Track B `bf16` 1.53e-05 |
| 16 | head dim 32 / 64 / 128 / 256 | 按 head dim 分档 tile/stages（smem 64KB/CTA 硬限内） | Track A headdim 扫描 16/16；Track B `hd128` 1.22e-04（hd32 厂商构建不支持，见下） |

矩阵规模：Track A 配置矩阵 = head dim {32,64,128,256} × dtype {fp16,bf16} × 窗口 {全,因果,局部(8,0),对称(2,2),对角} × delta {方形,delta-2x,delta-local} × {alpha, scaling_seqlen 默认} × context/target {无,g1,g2,delta 组合}；Track B 确定性电池 16 配置（14 数值比对 + 2 错误契约）。

## 不支持清单（7）

| # | 算子功能 | 不支持原因 | 取证 |
|---|---|---|---|
| 1 | rab / drab（相对注意力偏置）前向/反向 | 上游未实现（参考构建自身未编译该特性；本移植对齐其报错文案，属有意裁剪对齐） | 参考构建传 rab 报 "This hstu attention build does not support has_rab."（厂商 wheel 实证）；本移植 CPU 单测契约 PASS |
| 2 | paged kv-cache 推理算子（kv_cache/page_offsets/page_ids/last_page_lens/cu_seqlens_t） | 有意裁剪（参考构建该路径行为未核验、源不可得；未移植） | 调用报 NotImplementedError；CPU 单测契约 PASS |
| 3 | GQA 算子（nheads_k < nheads） | 编译器缺口 + 契约收缩：hcTriton 混合维度 dot 族（DQ≠DV）非确定性垃圾值实证（跨进程 absmax 0.31/512/44608 漂移）；参考构建虽支持，本移植显式报错收缩契约 | AGENTS.md §5.2-7 实证；Track A vdim 拒绝 PASS |
| 4 | flash 路径显式 jagged_mask | 有意裁剪（参考构建该路径未核验、未移植） | 调用报 NotImplementedError；CPU 单测契约 PASS |
| 5 | FP8 / HSTU-3 线 | 硬件门控：本世代 Mars GPU 无 FP8 硬件支持（仿真/门控为 htcore1600 世代专属）；参考 wheel 亦为 fp16/bf16 线 | AGENTS.md §7 |
| 6 | func 自定义逐点函数钩子 | 有意裁剪（未移植） | 调用报 NotImplementedError |
| 7 | DV≠DQ 混合 head dim（value 维宽于 query 维） | 编译器缺口（同 #3 混合维度 dot 族不稳定）；参考构建 native 层本就拒绝 DV≠DQ，本移植对齐 | Track A vdim 拒绝（vendor parity 文案）PASS；Track B `vdim` 双方同文案（SKIP=错误契约一致） |

注：hd32 在支持清单 #16 内（本移植超集支持，对 fp32 参考验证通过）；厂商参考构建 native 层报 "head_size should be 64, 128, or 256" 拒绝 hd32，故 Track B 该项为错误契约 SKIP（双方行为差异已取证，非本移植缺陷）。