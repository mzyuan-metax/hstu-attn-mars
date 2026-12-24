# AGENTS.md — hstu-attn-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、移植概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：HSTU（Hierarchical Sequential Transduction Unit）注意力算子，
  版本线 **1.0**（`hstu_attn/__init__.py` 的 `__version__`）。
- **Mars 版本**：`hstu_attn1.0-hpcc3.10.2.6`（wheel 本地版本段同此，setuptools
  规范化后以 `pip install` 实测为准）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore1000。
- **移植概要**：参考 HSTU attention 包为预编译 native wheel（CUDA 风格内核，
  厂商构建），其内核源不可得。本移植保留其 **Python API 契约**（函数签名、
  参数校验、错误文案、autograd 形态），内核以 **hcTriton 重写**为 varlen
  前向/后向 Triton kernel——纯 Python 包（`py3-none-any`），无 native
  extension，无 cu-bridge 依赖。语义经厂商参考 wheel 实证反推（见 §5 取证
  结论），双轨验证（vs fp32 torch 参考 + vs 厂商参考 oracle）。
- **分支**：`main`（基线）+ `1.0`（版本分支）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify）——本包为
  Triton 重实现，未走符号替换路线。
- **权威规则表**：`mars-hpcc-vllm` 技能 `references/rules.json`。
- **本包迁移案例**：本地技能 `mars-hpcc-offline-build` §7.2（厂商 wheel 取证
  四件套 + A-lite 路线决策树）。

## 3. 目录结构

- `hstu_attn/__init__.py` — 包入口，导出三个 API 函数 + 参考实现
- `hstu_attn/hstu_attn_interface.py` — 公共 API 面（autograd Function 封装、
  参数校验、错误契约），对齐参考包
- `hstu_attn/kernels.py` — hcTriton varlen 前向/后向 kernel 与 host 启动器
- `hstu_attn/reference.py` — 纯 PyTorch fp32 参考实现（CPU/GPU 可跑，
  含解析梯度），语义基准与单测基准
- `mars/PROMPT.md` — 完整提示词（环境检测/编译/安装/Demo/测试/收尾）
- `mars/requirements.txt` — 运行依赖单一事实源（精确版本）
- `mars/reports/ops-coverage.md` / `api-coverage.md` — 五类覆盖清单
  （本项目涉及算子 + 函数 API 两类）
- `mars/scripts/install_deps.sh` — 依赖安装（离线感知）
- `mars/tests/run_all.sh` — 功能测试一键入口（HPCC_PATH 自动 export）
- `mars/tests/test_reference_cpu.py` — CPU 单测（参考自洽/掩码结构/接口校验）
- `mars/tests/test_gpu_track_a.py` — GPU 双轨 A：kernel vs fp32 参考全配置
- `mars/tests/dump_hstu.py` — 确定性配置电池 + dump harness（仅用公共 API，
  同一脚本可在参考 oracle 环境与本移植环境双跑）
- `mars/tests/compare_dumps.py` — 双轨 B：两份 dump 目录逐项比对

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- 构建：Python ≥ 3.10 + setuptools。**无需 GPU、无需 cu-bridge、无需 CUDA
  工具链**（纯 Python wheel；Triton kernel 运行时 JIT）。
- 运行：Mars 版 torch（hcPyTorch）+ hcTriton（triton 3.6 线）+ Mars GPU。

### 4.2 环境变量（完整 export 块）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200   # hcTriton JIT 编译超时
```

### 4.3 编译器包装目录

不适用（无 native extension）。hcTriton JIT 由 triton 运行时自动驱动
htcc 工具链。

### 4.4 构建步骤（命令 + 产物）

```bash
cd <tree-root>
python3 setup.py bdist_wheel -d dist
# 产物: dist/hstu_attn-1.0+hstu_attn1.0-hpcc3.10.2.6-py3-none-any.whl
```

### 4.5 安装（隔离 venv，不污染共享环境）

```bash
~/fa-venv/bin/python -m venv --system-site-packages ~/venv-hstu
~/venv-hstu/bin/pip install --no-index --no-deps dist/hstu_attn-*.whl
# 运行借共享 venv 的 torch/hcTriton（--system-site-packages 不含 fa-venv，须显式 PYTHONPATH）：
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
```

### 4.6 内存/资源提示

- kernel 配置按 head dim 分档（见 §5.2-6：shared memory 64KB/CTA 硬限）；
  num_warps=4（256 线程），无 autotune。
- head dim 256 时 acc tile 32×256 fp32 = 32KB/program（256 线程 → 128B/线程），
  远低于 4KB/线程 private memory 上限。

## 5. 已知问题与规避（实机取证与编译总结）

### 5.1 厂商参考 wheel 取证结论（语义反推，真卡实证）

参考包（预编译 native wheel，1.0 版本线）取证四件套结论：

1. **Python 面**：`hstu_attn_varlen_func` / `hstu_attn_qkvpacked_func` /
   `flash_attn_varlen_func` 三入口；native 模块 4 个绑定
   （`varlen_fwd`/`varlen_bwd`/`varlen_fwd_jagged_mask`/`varlen_bwd_jagged_mask`，
   21/22 参数位）。
2. **核心语义**（fp16 真卡实证，max|diff| ~2.7e-3 = fp16 舍入级）：
   - `S = (Q @ K^T) * alpha`；`A = silu(S) * mask / scaling_seqlen`；`Out = A @ V`。
     **无 softmax、无行归一化**（逐点聚合注意力）。
   - `scaling_seqlen` 默认 `max_seqlen_q`；除法在 mask 之后、`@V` 之前。
   - 窗口约定（flash-attn 风格）：query i 对齐 key 位置 `i + (seqlen_k - seqlen_q)`
     （**末位对齐**，delta_q 语义实证），可见 key `j ∈ [i_pos - left, i_pos + right]`；
     `(-1,-1)`=全注意力、`(-1,0)`=因果、`(0,0)`=仅对角、`(2,2)`=对称窗（均实证）。
   - context 行（`i < num_contexts`）：对 key context 块（前 `seqlen_k - num_targets`
     列）**双向**可见（掩码 dump 实证）。
   - target 行（方形序列）：key context 块 + **组内因果**（组大小 =
     `target_group_size`，tgs=1/2/5 掩码 dump 全实证）；delta 序列见 §5.1-7。
   - 前向确定性（同输入双调用位级一致）、无输入 mutation（实证）。
   - 反向 = 上述前向公式的解析梯度（fp16 实证一致 ~2.1e-3）。
3. **特性缺口（参考构建自身）**：rab/drab **未编译**——传 rab 报
   "This hstu attention build does not support has_rab."（实证）。本移植对齐
   该行为（报同文案）。
4. **校验契约**（实证）：`max_seqlen_q > max_seqlen_k` / context|target +
   非因果窗口 / `has_drab` 无 rab → ValueError（文案照录参考包）。
5. **flash 路径**（`flash_attn_varlen_func`，jagged_mask=None）：已定论并移植——
   `out = silu(QK^T) @ V / divideNs`（divideNs 为除数，实证 2.0/0.5 双方向），
   `window_size` 带掩码生效，**`causal` 参数为 no-op**（jagged_mask=None 时参考构建
   忽略之，causal True/False 输出位级一致）。显式 `jagged_mask != None` 路径未核验、
   未移植（报 NotImplementedError）。
6. **paged kv-cache 推理路径**：API 面存在，行为未核验；**未移植**
   （报 NotImplementedError）。
7. **delta_q + context/target 组合**（probe 实证）：delta 模式（seqlen_q < seqlen_k）下
   `target_group_size` **无效**（tgs=1/2/5 掩码位级一致）——target 行 = key context 块 +
   key target 块**末位对齐因果**（无分组限制）；分组逻辑仅方形序列（seqlen_q == seqlen_k）
   生效。key context 块 = 前 `seqlen_k - num_targets` 列（非 num_contexts 列）。
   本移植按此实证行为实现（kernel 内 square/delta 分支）。
8. **GQA**：参考构建支持 nheads_k < nheads（实证 nheads=4/nheads_k=2 输出正常）；
   本移植不支持（显式报错）。缺口，见 §7。
9. **v 维约束**：参考构建 native 层要求 v 的 head 维与 q 一致（报
   "v must have shape (total_k, num_heads_k, head_size)"）；本移植对齐该约束。
10. **seqlen_q > seqlen_k**：native 层不拦截（实证可运行），Python 层拦截
    （ValueError，文案照录）；本移植行为一致（Python 层拦截）。
11. **head dim 实建范围与文档不符**：METADATA 称 HSTU-2 支持 32/64/128/256，
    但该构建 native 层报 "head_size should be 64, 128, or 256"（hd32 实证
    拒绝）。本移植超集支持 32（对 fp32 参考验证通过）；oracle 比对不含 hd32。

### 5.2 hcTriton 适配要点

1. **无 softmax 红利**：HSTU 前向/反向均无行 max/sum 归约 → 天然避开
   `tl.sum`/`tl.max` 与 `hpcc.shfl.sync` 缺口（本批两大已知后端缺口均不触及）。
2. **无 `tl.trans`**：转置操作数（K^T/V^T/Q^T/dO^T）一律 stride 转置加载，
   规避布局转换路径；K/V/Q/dO 在反向 kernel 内双载（转置 + 常规），L2 命中。
3. **silu 全程 fp32**：`sigmoid`/`silu`/`silu'` 在 fp32 tile 上计算，
   `tl.dot` 输入回转 fp16/bf16，累加 fp32——bf16 `tl.sum` 缺口不触及。
4. **反向确定性**：dq kernel（q-tile 所有权）+ dk/dv kernel（k-tile 所有权），
   无原子累加 → 逐位可复现（优于参考包的非确定性反向；参考接口 `deterministic`
   参数恒 False，本移植不区分）。
5. **64-lane warp**：num_warps=4（256 线程）实测安全；未用 autotune
   （无配置裁剪问题）。
6. **shared memory 64KB/CTA 硬限**：反向 dq/dkdv kernel 每轮多 tile 加载
   （K/V/Q/dO 转置+常规双载），num_stages≥2 时 hd64 即超（实测 Required 72KB）。
   tile/stages 按 head dim 分档（hd≤32: 64×64/stages2；hd64: 64×64/stages1；
   hd128: 64×32 或 32×32/stages1；hd256: 32×32 或 16×16/stages1），全部实编译验证。
7. **混合维度 dot 族不稳定（后端缺口实证）**：同一 kernel 内 DQ 维与 DV 维两套
   dot（如 dkdv 的 st=DQ 维 / dst、acc_dv=DV 维）在 DQ≠DV 时产生**非确定性垃圾值**
   （跨进程 absmax 0.31/512/44608 漂移；对照 DQ==DV 全部确定性通过）。参考构建
   本就拒绝 DV≠DQ，本移植收缩为 DV==DQ 契约绕开；后端修复后可恢复超集支持。
8. **`tl.where` 谓词须 i1**：运行时布尔标量（如 `seqlen_k == seqlen_q`）直接传入，
   勿 `.to(tl.int32)` 后再作 where 条件。

### 5.3 实机踩坑

1. **参考 wheel 的 `hstu_attn_varlen_func` 默认窗口是 `(-1,-1)`（全注意力）**，
   不是因果——对拍时漏传 `window_size=(-1,0)` 会得到完全不同的输出（曾误判为
   kernel 不一致，实为默认值差异）。
2. 共享 GPU 上并发负载可致 CUDA 上下文创建排队变慢（queue block 创建超时重试），
   功能测试遇超时先查 `ht-smi` 负载再疑 kernel。
3. **CPU 契约测试不得对已支持路径传 CPU 张量**：flash 路径（jagged_mask=None）
   支持后，旧「flash stub raises」检查会穿透到 kernel 启动器，在 CPU 张量上
   报 Triton "Pointer argument cannot be accessed"（非契约异常）——接口校验
   测试应改用显式 `jagged_mask` 拒绝路径（2026-12-24 测试闭环修复）。
4. 厂商 oracle venv 借共享 torch：运行 `dump_hstu.py` 须
   `PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages`（run_all.sh 已自动处理）。

## 6. 验证状态（真卡已完成）

环境：Mars GPU（htcore1000，64-lane warp），HTHPCC SDK 3.10.2.6，
torch 2.13.1+torch2.13.1-hpcc3.10.2.6，triton 3.6.0+mars3.10.2.6（hcTriton），Python 3.12。
venv-hstu 安装物与 HEAD 逐字节一致（md5 核对，2026-12-24）。

### 6.1 CPU 单测（`mars/tests/test_reference_cpu.py`）

35/35 PASS（2026-12-24 复跑）：参考 fwd/bwd 自洽（5 种窗口 × autograd 对照，
20 项）、掩码结构性质
（delta 因果/全/局部/ctx 双向/target 组内因果 tgs1/tgs2）、接口校验契约、
silu 逐点锚点（vs softmax 区分）。
注：flash 路径支持后旧「flash stub raises」检查失效（穿透至 kernel 启动器），
已改为显式 `jagged_mask` 拒绝契约（§5.3-3）。

### 6.2 双轨 A：kernel vs fp32 torch 参考（`mars/tests/test_gpu_track_a.py`）

**64/64 PASS**（判过线 fp16 ≤2e-2 / bf16 ≤5e-2，梯度容差 max(2e-2, 5%·|ref|)）：

| 配置组 | 覆盖 | 结果 |
|---|---|---|
| headdim 扫描 | 32/64/128/256 × fwd/dq/dk/dv（delta_q 因果） | 16/16 |
| dtype | fp16/bf16 因果 fwd+bwd | 8/8 |
| 掩码模式 | full/local(8,0)/local(2,2)/diag(0,0) × fwd+bwd | 16/16 |
| delta_q | delta-2x（16,8/64,64）、delta-local（32/48 窗 8,0） | 8/8 |
| alpha | alpha=0.5 fwd+bwd（链式因子验证） | 4/4 |
| v 维约束 | DV≠DQ 拒绝（vendor parity 文案） | 1/1 |
| context/target | ctx-tgt-g1/g2（方形）fwd+bwd | 8/8 |
| qkvpacked | varlen 等价 + bwd 有限性 | 2/2 |
| ctx/tgt bwd | 方形 ctx/tgt 反向 vs 解析梯度 | 含于上 |

### 6.3 双轨 B：vs 厂商参考 oracle（`mars/tests/dump_hstu.py` + `compare_dumps.py`）

同一确定性配置电池（seed 固定）在厂商 oracle venv 与本移植 venv 双跑，
逐配置比对 out/dq/dk/dv（容差 2e-2 abs 或 2e-2 rel）：**14/14 PASS，0 FAIL**。

| 配置 | worst diff | 备注 |
|---|---|---|
| basic（delta 因果 fp16） | 9.77e-04 | fp16 噪声级 |
| full / window / window_sym | ≤1.95e-03 | |
| bf16 | 1.53e-05 | |
| hd128 | 1.22e-04 | |
| ctx_tgt（tgs1 方形） | 1.91e-06 | 近位级一致 |
| ctx_tgt_g2 | 1.95e-03 | |
| delta_ctx | 3.81e-06 | delta 规则近位级一致 |
| alpha（0.5） | 9.77e-04 | |
| flash_full / div2 / win | ≤1.56e-02 | flash_full out absmax 140 → 相对 ~1.1e-4 |
| qkvpacked | 4.88e-04 | |

SKIP 2 项（错误契约一致）：hd32（厂商构建报 "head_size should be 64, 128,
or 256"——见 §5.1-11；本移植超集支持 32，Track A 对 fp32 参考验证）、
vdim（双方同文案拒绝）。

### 6.4 测试覆盖明细（2026-12-24 功能测试闭环）

- **一键复现**：`bash mars/tests/run_all.sh`（GPU 卡经 `flock` 排队；
  HPCC_PATH/PYTHONPATH 自动 export；厂商 oracle venv 在位时自动跑双轨 B）。
- **结果**：CPU 35/35、双轨 A 64/64、双轨 B 14/14 PASS + 2 错误契约 SKIP，
  全绿（日志存档工作区 evidence/）。
- **清单文件**：`mars/reports/ops-coverage.md`（算子 16/23 = 69.6%）、
  `mars/reports/api-coverage.md`（函数级 5/5 = 100%，参数级 35/48 = 72.9%，
  错误契约 11/11）。不涉及 CLI/服务/Web 三类（无对应面，不建清单）。
- **分支等价**：`git diff --stat main origin/1.0` 为空——两分支同指
  170b539，树逐字节一致，「1.0 由 main 测试覆盖」（2026-12-24 核实）。
- 测试辅助注意：selective_scan 类 API 返回裸 tensor vs 元组的分支差异不触及
  本包（三入口均返回裸 tensor）；mamba 批星号解包坑与本包无关。

## 7. 已知限制 / 边界

- **rab/drab 不提供**：参考构建同样未编译（报同文案）；调用方若需相对偏置，
  需上游提供含 rab 的参考构建后另行移植。
- **paged kv-cache 推理路径不提供**：报 NotImplementedError；训练/常规推理
  （非分页）路径不受影响。
- **FP8/HSTU-3 线不在范围**：本世代 Mars GPU 无 FP8 硬件支持（仿真/门控仅
  htcore1600 世代专属）；参考 wheel 亦为 HSTU-2 线（fp16/bf16）。
- **`func` 自定义钩子不提供**：报 NotImplementedError。
- **量化门控**：本算子仅 fp16/bf16 路径，无 INT8/INT4/FP8 量化分支，
  量化门控不适用。
- **head dim 约束**：32/64/128/256（2 的幂且 ≥16）；value 维须与 query 维一致
  （对齐参考构建 native 约束；混合维度 dot 族有后端不稳定实证，见 §5.2-7）。
- **GQA 不支持**：nheads_k 须等于 nheads（显式报错；参考构建支持，缺口）。
- **flash 路径部分支持**：仅 jagged_mask=None（silu/full + divideNs 除数 + 窗口带）；
  显式 jagged_mask 报 NotImplementedError；causal 参数为 no-op（参考构建行为）。
- **seqlen_q ≤ seqlen_k 约束**：与参考一致（违反报 ValueError）。

## 8. 相关技能

- `mars-hpcc-offline-build`（取证四件套 / 路线决策树 / venv 范式）
- `mars-hpcc-flash-prefill`（纯 Python+hcTriton py3-none-any 先例）
- `mars-hpcc-dev-frameworks`（hcTriton 后端缺口知识）
- `mars-hpcc-github`（发布规范）
- `mars-hpcc-gpu-specs`（硬件规格 / MMA 能力矩阵）
