# PERF — hstu-attn-mars 性能台账（2026-12-26 优化轮 #26）

> 方法：`mars/benchmarks/mars_perf.py`（hstu_attn_varlen_func 时延中位 n=20；
> T=4096 H=8 D=128 bf16 单序列 varlen 口径）vs 同导出 flash_attn_varlen_func 参照。
> 真机：Mars GPU0 pin，fa-venv + triton-mars 3.6（PYTHONPATH 源口径）。
> 复现：`PYTHONPATH=<hstu-pkg> CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，T4096 H8 D128 bf16）

| 核 | 时延 ms | 等效 TFLOPS |
|---|---|---|
| hstu_attn_varlen（HSTU 核） | **1.787** | **38.5** |
| flash_attn_varlen（同族参照） | 1.868 | 36.8 |

## 解读与优化结论

1. **HSTU 核与同族 flash varlen 持平偏优**（1.787 vs 1.868 ms）——hcTriton 重写核
   （varlen 前向/后向）在 Mars 栈处于 triton 注意力能力带（FA4 级同族 21–38 TFLOPS
   带宽内），无异常慢面。
2. 等效 TFLOPS 按稠密 FLOPs 口径计（HSTU silu 注意力含 pointwise 项——实际有效
   计算略低于矩阵乘口径）；跨核类别对照（vs SDPA 稠密 187 TFLOPS 级）口径同
   flash-prefill 台账入档防误读。
3. 生成推荐语义面（context/target 掩码 + 相对窗口）的扫描面待后续轮补。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc PYTHONPATH=<hstu-pkg>
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
