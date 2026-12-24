# CPU-only unit tests for the HSTU reference semantics.
#
# Run conditions: any machine with torch (no GPU required). One-click entry:
# mars/tests/run_all.sh. HPCC_PATH is auto-exported below (before the torch
# import) so the Mars torch build picks up its hpcc backend even when the
# shell did not set it.
#
# Run: python mars/tests/test_reference_cpu.py   (from the tree root)
#
# SPDX-License-Identifier: Apache-2.0
import sys
import os

# Auto-export HPCC_PATH (Mars torch gates USE_HPCC on it) — before torch import.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from hstu_attn.reference import (
    hstu_attn_ref,
    hstu_attn_grad_ref,
    build_window_mask,
    build_ctx_tgt_mask,
)

PASS = 0
FAIL = 0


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
    return torch.tensor(t, dtype=torch.int32)


def test_reference_vs_autograd():
    print("== reference fwd vs autograd of same formula ==")
    torch.manual_seed(0)
    B, H, D = 3, 4, 64
    sq_list, sk_list = [32, 16, 48], [48, 48, 64]
    cu_q, cu_k = cu(sq_list), cu(sk_list)
    q = torch.randn(sum(sq_list), H, D)
    k = torch.randn(sum(sk_list), H, D)
    v = torch.randn(sum(sk_list), H, D)
    for window in [(-1, -1), (-1, 0), (8, 0), (4, 4), (0, 0)]:
        ref = hstu_attn_ref(q, k, v, cu_q, cu_k, max(sq_list), max(sk_list),
                            window_size=window, scaling_seqlen=float(max(sq_list)))
        # autograd path: rebuild same formula with grad-enabled leaves
        lq = q.clone().requires_grad_(True)
        lk = k.clone().requires_grad_(True)
        lv = v.clone().requires_grad_(True)
        outs = []
        for b in range(B):
            qs, qe = int(cu_q[b]), int(cu_q[b + 1])
            ks, ke = int(cu_k[b]), int(cu_k[b + 1])
            sq, sk = qe - qs, ke - ks
            Q, K, V = lq[qs:qe], lk[ks:ke], lv[ks:ke]
            S = torch.einsum("qhd,khd->hqk", Q, K)
            m = build_window_mask(sq, sk, window, q.device)
            A = F.silu(S) * m.unsqueeze(0).float() / float(max(sq_list))
            outs.append(torch.einsum("hqk,khd->qhd", A, V))
        cat = torch.cat(outs, 0)
        g = torch.randn_like(cat)
        cat.backward(g)
        d = (cat.detach() - ref.float()).abs().max().item()
        check(f"fwd match window={window}", d < 1e-5, f"diff={d}")
        # grad ref vs autograd
        gq, gk, gv = hstu_attn_grad_ref(g, q, k, v, cu_q, cu_k, max(sq_list), max(sk_list),
                                        window_size=window, scaling_seqlen=float(max(sq_list)))
        for nm, a, b in [("dq", gq, lq.grad), ("dk", gk, lk.grad), ("dv", gv, lv.grad)]:
            d = (a - b).abs().max().item()
            check(f"grad {nm} match window={window}", d < 1e-4, f"diff={d}")


def test_mask_structure():
    print("== mask structural properties ==")
    # window causal end-align: sq=2, sk=4 -> query 0 sees keys 0..2, query 1 sees 0..3
    m = build_window_mask(2, 4, (-1, 0), torch.device("cpu"))
    check("causal delta row0", m[0].tolist() == [True, True, True, False])
    check("causal delta row1", m[1].tolist() == [True, True, True, True])
    # full
    m = build_window_mask(3, 3, (-1, -1), torch.device("cpu"))
    check("full mask", m.all().item())
    # local (1, 0), square
    m = build_window_mask(4, 4, (1, 0), torch.device("cpu"))
    check("local(1,0) diag+prev", m[2].tolist() == [False, True, True, False])
    # ctx/target: C=2, T=3, tgs=1 -> ctx rows bidir over ctx; tgt rows: ctx + self
    m = build_ctx_tgt_mask(5, 5, 2, 3, 1, torch.device("cpu"))
    check("ctx row0 bidir ctx", m[0].tolist() == [True, True, False, False, False])
    check("ctx row1 bidir ctx", m[1].tolist() == [True, True, False, False, False])
    check("tgt row2 sees ctx+self (tgs=1)", m[2].tolist() == [True, True, True, False, False])
    check("tgt row4 sees ctx+self (tgs=1)", m[4].tolist() == [True, True, False, False, True])
    # tgs=2: groups of targets {2,3},{4}; within-group causal
    m = build_ctx_tgt_mask(5, 5, 2, 3, 2, torch.device("cpu"))
    check("tgs2 row3 sees ctx+grp{2,3}", m[3].tolist() == [True, True, True, True, False])
    check("tgs2 row4 sees ctx+self only", m[4].tolist() == [True, True, False, False, True])


def test_interface_validation():
    print("== interface validation errors (CPU-importable checks) ==")
    # validation runs before any kernel launch; use tiny CPU tensors
    import hstu_attn
    cu1 = cu([4])
    q = torch.randn(4, 2, 16)
    k = torch.randn(4, 2, 16)
    v = torch.randn(4, 2, 16)
    try:
        hstu_attn.hstu_attn_varlen_func(q, k, v, cu1, cu1, 8, 4)  # max_sq > max_sk
        check("max_sq>max_sk raises", False)
    except ValueError as e:
        check("max_sq>max_sk raises", "seq_len_q" in str(e))
    try:
        hstu_attn.hstu_attn_varlen_func(
            q, k, v, cu1, cu1, 4, 4,
            num_contexts=torch.tensor([2], dtype=torch.int32),
            window_size=(-1, -1))
        check("ctx+noncausal raises", False)
    except ValueError as e:
        check("ctx+noncausal raises", "context is True" in str(e))
    try:
        hstu_attn.hstu_attn_varlen_func(q, k, v, cu1, cu1, 4, 4, rab=torch.ones(1, 4, 4))
        check("rab raises", False)
    except ValueError as e:
        check("rab raises has_rab message", "has_rab" in str(e))
    try:
        hstu_attn.hstu_attn_varlen_func(q, k, v, cu1, cu1, 4, 4,
                                        kv_cache=torch.zeros(1))
        check("paged raises", False)
    except NotImplementedError:
        check("paged raises", True)
    # the flash None path is supported (numerics covered on GPU); the
    # CPU-checkable contract is the explicit jagged_mask rejection
    try:
        hstu_attn.flash_attn_varlen_func(
            q, k, v, cu1, cu1, 4, 4, jagged_mask=torch.ones(1, 4, 4))
        check("flash jagged_mask raises", False)
    except NotImplementedError:
        check("flash jagged_mask raises", True)


def test_silu_semantics_anchor():
    print("== silu pointwise anchor (no softmax normalization) ==")
    # row sum of A need not be 1: check ref output differs from softmax variant
    torch.manual_seed(3)
    q = torch.randn(8, 2, 32)
    k = torch.randn(8, 2, 32)
    v = torch.randn(8, 2, 32)
    cu1 = cu([8])
    ref = hstu_attn_ref(q, k, v, cu1, cu1, 8, 8, window_size=(-1, 0), scaling_seqlen=8.0)
    S = torch.einsum("qhd,khd->hqk", q.float(), k.float())
    m = build_window_mask(8, 8, (-1, 0), q.device)
    sm = torch.softmax(S.masked_fill(~m.unsqueeze(0), float("-inf")), -1)
    sm_out = torch.einsum("hqk,khd->qhd", sm, v.float())
    d = (sm_out - ref.float()).abs().max().item()
    check("hstu != softmax output", d > 0.1, f"diff={d}")
    # manual silu formula
    A = F.silu(S) * m.unsqueeze(0).float() / 8.0
    man = torch.einsum("hqk,khd->qhd", A, v.float())
    d = (man - ref.float()).abs().max().item()
    check("manual silu formula matches ref", d < 1e-6, f"diff={d}")


if __name__ == "__main__":
    test_reference_vs_autograd()
    test_mask_structure()
    test_interface_validation()
    test_silu_semantics_anchor()
    print(f"\nRESULT: PASS=*** FAIL={FAIL}")
    sys.exit(1 if FAIL else 0)