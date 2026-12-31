# hstu-attn-mars

[中文版](README_CN.md)

## 1. Overview

HSTU (Hierarchical Sequential Transduction Unit) attention is a high-performance attention kernel for generative recommender systems, with a full backward pass. Key characteristics:
1. Pointwise SiLU aggregation instead of softmax; no row normalization.
2. Recommendation-sequence-specific masks: context/target structural masks, sliding-window / causal masks, diagonal-only windows.
3. Jagged (varlen) batched variable-length sequences.

This repository ports the operator to the Mars HTHPCC stack:
1. The reference HSTU attention package is a prebuilt native wheel whose kernel sources are unavailable, so this port keeps its **Python API contract** (function signatures, argument validation, error messages, autograd shape).
2. The kernels are **rewritten in hcTriton** as varlen forward/backward Triton kernels — a pure-Python package (`py3-none-any`) with no native extension.
3. Semantics were reverse-engineered from the vendor reference wheel and verified on two tracks: vs fp32 torch reference, and vs vendor reference oracle.

> Upstream source (semantic reference): [facebookresearch/generative-recommenders](https://github.com/facebookresearch/generative-recommenders) (Apache-2.0).

### Version

| Branch | Version | Highlights |
|---|---|---|
| `main` / `1.0` | 1.0 | varlen fwd/bwd, fp16/bf16, all window / context-target masks, hcTriton backend |

> Version lines and release identifiers: see tags and [AGENTS.md](AGENTS.md); this
> section records upstream versions only.

## 2. Features

**Supported**:
1. `hstu_attn_varlen_func` / `hstu_attn_qkvpacked_func`: varlen forward + backward (dq/dk/dv), autograd integration.
2. Data types: FP16, BF16; head dims: 32 / 64 / 128 / 256 (value dim must match the query dim, aligned with the reference build).
3. Masks: full attention (`(-1,-1)`), causal (`(-1,0)`), sliding-window local (left/right), diagonal-only (`(0,0)`).
4. delta_q (`seqlen_q <= seqlen_k`, query tail-aligned to the key sequence).
5. Context/target structural masks: `num_contexts` / `num_targets` / `target_group_size` (bidirectional within the context block, causal within target groups).
6. `alpha` (QK^T scaling) and `scaling_seqlen` (output scaling, default `max_seqlen_q`).
7. Deterministic backward (tile-ownership partitioning, no atomic accumulation).

**Not supported / known limitations** (per-item reasons in the `mars/reports/` lists and [AGENTS.md](AGENTS.md)):
1. rab / drab (relative attention bias): the reference build also ships without this feature compiled in (error behavior aligned); not provided by this port.
2. Paged kv-cache inference path (`kv_cache`/`page_offsets`/`page_ids`/`last_page_lens`/`cu_seqlens_t`): raises NotImplementedError.
3. Grouped-query attention (nheads_k < nheads): not supported (explicit error; the reference build supports it — see AGENTS.md known limitations).
4. Flash path with explicit `jagged_mask`: not supported.
5. `flash_attn_varlen_func` (jagged_mask=None path): `out = silu(QK^T) @ V / divideNs` plus window-band mask; the `causal` argument is a no-op on this path (aligned with reference build behavior).
6. FP8 / HSTU-3 line: no FP8 hardware support on this generation of Mars GPU; out of porting scope.
7. Custom pointwise function hook `func`: not supported.

## 3. Functionality

**Core functionality**:
1. Attention layer of the HSTU sequence encoder for generative recommender systems (operator level): varlen/jagged batched forward and backward, context/target structural masks, sliding-window / causal / diagonal masks, pointwise silu aggregation (no softmax).
2. Use cases: training and regular (non-paged) inference; full autograd integration on the training side, deterministic (bit-reproducible) backward.

**Test coverage** (categories covered by this project: operators and function APIs; lists in `mars/reports/`, one-shot runner `mars/tests/run_all.sh`, per-item data in [AGENTS.md](AGENTS.md)):

| Coverage category | Result | List |
|---|---|---|
| Operators | 16/23 supported (69.6%); track A (vs fp32 torch reference) 64/64 pass; track B (vs vendor reference oracle) 14/14 pass (+ 2 error-contract SKIPs with consistent behavior) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function APIs | function level 5/5 (100%); parameter level 35/48 (72.9%); error contracts 11/11 aligned | [api-coverage.md](mars/reports/api-coverage.md) |

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
Functional-test hstu-attn-mars on a Mars HTHPCC machine:
1. Detect the environment: /opt/hpcc in place, ht-smi confirms the target GPU is idle, HPCC_PATH=/opt/hpcc;
2. Build: python3 setup.py bdist_wheel -d dist (pure Python, no device toolchain);
3. Install: pip install --no-index --no-deps dist/hstu_attn-*.whl;
4. Test: flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh
   (CPU unit tests + GPU track A vs fp32 reference + track B vs vendor oracle);
5. Wrap up: ht-smi confirms no leftover processes.
```

## 5. Build

```bash
python3 setup.py bdist_wheel -d dist
```

> Prerequisites: Python ≥ 3.10 + setuptools (pure-Python package; no GPU or CUDA toolchain needed to build); the runtime requires Mars-build torch and hcTriton. Full build environment, dependencies and on-machine notes: [AGENTS.md](AGENTS.md); dependencies see section 8.

## 6. Verification

```bash
python3 mars/tests/test_reference_cpu.py     # CPU: reference semantics / mask structure / interface checks
python3 mars/tests/test_gpu_track_a.py       # GPU: kernel vs fp32 torch reference (all fwd/bwd configs)
bash mars/tests/run_all.sh                   # one-shot: CPU + track A + track B (when the vendor oracle is present)
```

> Test conditions: Mars GPU; pass thresholds fp16 max|diff| ≤ 2e-2, bf16 ≤ 5e-2 (vs fp32 reference); per-item data in [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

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

1. Demo case: the single-sequence causal attention call above; varlen / context-target examples in `mars/tests/test_gpu_track_a.py`.
2. Model: attention layer of the HSTU sequence encoder for generative recommender systems (operator level; the full recommendation pipeline is out of scope).
3. Operator performance: baseline and optimization ledger in [mars/PERF.md](mars/PERF.md) and the verification-status section of [AGENTS.md](AGENTS.md).

## 8. Requirements

**Hardware**: Mars GPU.

**Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (includes the /opt/hpcc toolchain required by hcTriton JIT; exact build versions in [AGENTS.md](AGENTS.md)).

**Key dependencies** (exact pins in [mars/requirements.txt](mars/requirements.txt); installer [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh), offline-aware):

| Dependency | Version |
|---|---|
| torch (Mars build) | 2.13.1 |
| triton (hcTriton) | 3.6.0 |

## 9. Release

Each version is released as a tag with a prebuilt wheel attached; see the [Releases](../../releases) page.
License and citation: see [LICENSE](LICENSE) (Apache-2.0); if this work helps your research, please cite the original paper:

```bibtex
@inproceedings{zhai2024hstu,
  title={Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations},
  author={Zhai, Jiaqi and others},
  booktitle={International Conference on Machine Learning},
  year={2024}
}
```

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.