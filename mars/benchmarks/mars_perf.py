#!/usr/bin/env python3
"""hstu-attn-mars perf baseline (HSTU varlen attention kernel latency)."""
import statistics
import time

import torch
from hstu_attn import hstu_attn_varlen_func, flash_attn_varlen_func

T, H, D = 4096, 8, 128
DT = torch.bfloat16
q = torch.randn(T, H, D, device="cuda", dtype=DT)
k = torch.randn(T, H, D, device="cuda", dtype=DT)
v = torch.randn(T, H, D, device="cuda", dtype=DT)
cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

def med(fn, iters=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

t_hstu = med(lambda: hstu_attn_varlen_func(q, k, v, cu, cu, T, T))
t_fa = med(lambda: flash_attn_varlen_func(q, k, v, cu, cu, T, T))
flops = 2 * 2 * T * T * H * D
print(f"hstu_varlen_ms={t_hstu:.3f} ({flops/(t_hstu/1000)/1e12:.1f} TFLOPS eff)")
print(f"flash_varlen_ref_ms={t_fa:.3f} ({flops/(t_fa/1000)/1e12:.1f} TFLOPS eff)")
print("HSTU_PERF_OK")
