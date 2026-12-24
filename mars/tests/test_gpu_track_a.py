# GPU dual-track verification, track A: this port's kernels vs the fp32
# torch reference (hstu_attn.reference). Track B (vs vendor oracle) uses
# dump_hstu.py + compare_dumps.py across the two venvs.
#
# Run conditions: Mars GPU required (CUDA_VISIBLE_DEVICES to select the
# card); HPCC_PATH is auto-exported below (before the torch import) so the
# Mars torch build picks up its hpcc backend even when the shell did not
# set it. One-click entry: mars/tests/run_all.sh. hcTriton JIT compiles
# kernels on first run (heavy; HTCC_TOOLCHAIN_PROGRAM_TIMEOUT applies).
#
# Usage (GPU machine, from the tree root):
#   python mars/tests/test_gpu_track_a.py [--quick]
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import sys
import os

# Auto-export HPCC_PATH (Mars torch gates USE_HPCC on it) — before torch import.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import hstu_attn  # this port
from hstu_attn import hstu_attn_varlen_func, hstu_attn_qkvpacked_func
from hstu_attn.reference import hstu_attn_ref, hstu_attn_grad_ref

DEV = "cuda"
PASS = 0
FAIL = 0
TOL_FP16 = 2e-2
TOL_BF16 = 5e-2


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {extra}")


def cu(lens):
    t = [0]
    for x in lens:
        t.append(t[-1] + x)
    return torch.tensor(t, dtype=torch.int32, device=DEV)


def gen(seed, sq_list, sk_list, H, D, DV=None, dtype=torch.float16):
    DV = DV or D
    torch.manual_seed(seed)
    q = torch.randn(sum(sq_list), H, D, dtype=dtype, device=DEV)
    k = torch.randn(sum(sk_list), H, D, dtype=dtype, device=DEV)
    v = torch.randn(sum(sk_list), H, DV, dtype=dtype, device=DEV)
    return q, k, v


def run_fwd_bwd(name, seed, sq_list, sk_list, H, D, DV=None, dtype=torch.float16,
                window_size=(-1, 0), alpha=1.0, num_contexts=None, num_targets=None,
                target_group_size=1, scaling=None):
    max_sq, max_sk = max(sq_list), max(sk_list)
    if scaling is None:
        scaling = float(max_sq)
    q, k, v = gen(seed, sq_list, sk_list, H, D, DV, dtype)
    cu_q, cu_k = cu(sq_list), cu(sk_list)
    tol = TOL_FP16 if dtype == torch.float16 else TOL_BF16

    # --- forward vs reference ---
    qg = q.clone().requires_grad_(True)
    kg = k.clone().requires_grad_(True)
    vg = v.clone().requires_grad_(True)
    out = hstu_attn_varlen_func(
        qg, kg, vg, cu_q, cu_k, max_sq, max_sk,
        num_contexts=num_contexts, num_targets=num_targets,
        target_group_size=target_group_size,
        window_size=window_size, alpha=alpha,
    )
    torch.cuda.synchronize()
    ref = hstu_attn_ref(
        q, k, v, cu_q, cu_k, max_sq, max_sk,
        num_contexts=num_contexts, num_targets=num_targets,
        target_group_size=target_group_size,
        window_size=window_size, alpha=alpha, scaling_seqlen=scaling,
    )
    # interface slices output to head_dim channels; reference computes full DV
    ref_cmp = ref[:, :, : out.shape[2]]
    d = (out.float() - ref_cmp.float()).abs().max().item()
    finite = torch.isfinite(out).all().item()
    check(f"{name} fwd", finite and d <= tol, f"diff={d:.4e} tol={tol} finite={finite}")

    # --- backward vs analytic grad ref ---
    g = torch.randn_like(out) * 0.05
    out.backward(g)
    torch.cuda.synchronize()
    # reference computes the full (unsliced) output; pad grad to its width
    dv_dim = v.shape[2]
    g_ref = g
    if g.shape[2] < dv_dim:
        g_ref = torch.cat([g, torch.zeros(
            g.shape[0], g.shape[1], dv_dim - g.shape[2],
            dtype=g.dtype, device=g.device)], dim=2)
    gq, gk, gv = hstu_attn_grad_ref(
        g_ref, q, k, v, cu_q, cu_k, max_sq, max_sk,
        num_contexts=num_contexts, num_targets=num_targets,
        target_group_size=target_group_size,
        window_size=window_size, alpha=alpha, scaling_seqlen=scaling,
    )
    for nm, got, want in [("dq", qg.grad, gq), ("dk", kg.grad, gk), ("dv", vg.grad, gv)]:
        dd = (got.float() - want.float()).abs().max().item()
        wf = want.abs().max().item()
        rel_ok = dd <= max(tol, 0.05 * wf)  # allow 5% of grad scale for fp16 accum noise
        check(f"{name} bwd {nm}", torch.isfinite(got).all().item() and rel_ok,
              f"diff={dd:.4e} ref_absmax={wf:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU required"
    print("torch:", torch.__version__)

    if not args.quick:
        print("== headdim sweep (causal, delta_q, fp16) ==")
        for D in (32, 64, 128, 256):
            run_fwd_bwd(f"hd{D}", seed=200 + D, sq_list=[32, 16], sk_list=[48, 48],
                        H=4, D=D)
    print("== dtypes ==")
    run_fwd_bwd("fp16-causal", seed=301, sq_list=[32, 16], sk_list=[48, 48], H=4, D=64)
    run_fwd_bwd("bf16-causal", seed=302, sq_list=[32, 16], sk_list=[48, 48], H=4, D=64,
                dtype=torch.bfloat16)
    print("== mask modes (square) ==")
    run_fwd_bwd("full", seed=310, sq_list=[48], sk_list=[48], H=4, D=64,
                window_size=(-1, -1))
    run_fwd_bwd("local(8,0)", seed=311, sq_list=[48], sk_list=[48], H=4, D=64,
                window_size=(8, 0))
    run_fwd_bwd("local(2,2)", seed=312, sq_list=[48], sk_list=[48], H=4, D=64,
                window_size=(2, 2))
    run_fwd_bwd("diag(0,0)", seed=313, sq_list=[48], sk_list=[48], H=4, D=64,
                window_size=(0, 0))
    print("== delta_q variants ==")
    run_fwd_bwd("delta-2x", seed=320, sq_list=[16, 8], sk_list=[64, 64], H=4, D=64)
    run_fwd_bwd("delta-local", seed=321, sq_list=[32], sk_list=[48], H=4, D=64,
                window_size=(8, 0))
    print("== alpha scaling ==")
    run_fwd_bwd("alpha0.5", seed=330, sq_list=[24], sk_list=[24], H=2, D=64, alpha=0.5)
    print("== v_dim != q_dim rejected (vendor parity) ==")
    torch.manual_seed(340)
    qv_ = torch.randn(16, 2, 64, dtype=torch.float16, device=DEV)
    kv_ = torch.randn(16, 2, 64, dtype=torch.float16, device=DEV)
    vv_ = torch.randn(16, 2, 128, dtype=torch.float16, device=DEV)
    try:
        hstu_attn_varlen_func(qv_, kv_, vv_, cu([16]), cu([16]), 16, 16)
        check("vdim rejected", False, "no error raised")
    except ValueError as e:
        check("vdim rejected", "head_size" in str(e), str(e)[:80])
    print("== context/target (semantics pending reference confirmation) ==")
    ctx = torch.tensor([6], dtype=torch.int32, device=DEV)
    tgt = torch.tensor([10], dtype=torch.int32, device=DEV)
    run_fwd_bwd("ctx-tgt-g1", seed=350, sq_list=[16], sk_list=[16], H=4, D=64,
                num_contexts=ctx, num_targets=tgt, target_group_size=1)
    run_fwd_bwd("ctx-tgt-g2", seed=351, sq_list=[16], sk_list=[16], H=4, D=64,
                num_contexts=ctx, num_targets=tgt, target_group_size=2)
    print("== qkvpacked equivalence ==")
    torch.manual_seed(360)
    q = torch.randn(48, 4, 64, dtype=torch.float16, device=DEV)
    k = torch.randn(48, 4, 64, dtype=torch.float16, device=DEV)
    v = torch.randn(48, 4, 64, dtype=torch.float16, device=DEV)
    cu1 = cu([48])
    o1 = hstu_attn_varlen_func(q, k, v, cu1, cu1, 48, 48)
    o2 = hstu_attn_qkvpacked_func(torch.stack([q, k, v], dim=1).contiguous(),
                                  cu1, cu1, 48, 48)
    torch.cuda.synchronize()
    d = (o1.float() - o2.float()).abs().max().item()
    check("qkvpacked == varlen", d < 1e-3, f"diff={d:.4e}")
    # qkvpacked backward
    qkv = torch.stack([q, k, v], dim=1).contiguous().requires_grad_(True)
    o3 = hstu_attn_qkvpacked_func(qkv, cu1, cu1, 48, 48)
    o3.backward(torch.randn_like(o3))
    torch.cuda.synchronize()
    check("qkvpacked bwd finite", torch.isfinite(qkv.grad).all().item())

    print(f"\nRESULT: PASS=*** FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
