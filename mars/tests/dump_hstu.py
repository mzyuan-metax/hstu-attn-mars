# Deterministic HSTU config battery + dump harness.
#
# Uses ONLY the public API of whatever `hstu_attn` package is importable in
# the current interpreter — so the SAME script run under the vendor oracle
# venv and under this port's venv produces comparable dumps.
#
# Run conditions: Mars GPU required. HPCC_PATH is auto-exported below
# (before the torch import). Run once per venv (vendor oracle + this port),
# then compare with compare_dumps.py. One-click entry: mars/tests/run_all.sh.
#
# Usage: python mars/tests/dump_hstu.py --out <dir> [--tag <name>] [--cases a,b,c]
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import sys

# Auto-export HPCC_PATH (Mars torch gates USE_HPCC on it) — before torch import.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import torch

DEV = "cuda"


def cu(lens):
    t = [0]
    for x in lens:
        t.append(t[-1] + x)
    return torch.tensor(t, dtype=torch.int32, device=DEV)


def make_inputs(seed, B, sq_list, sk_list, H, D, DV=None, dtype=torch.float16):
    DV = DV or D
    torch.manual_seed(seed)
    q = torch.randn(sum(sq_list), H, D, dtype=dtype, device=DEV)
    k = torch.randn(sum(sk_list), H, D, dtype=dtype, device=DEV)
    v = torch.randn(sum(sk_list), H, DV, dtype=dtype, device=DEV)
    return q, k, v


def cfg_basic():
    return dict(seed=101, B=2, sq=[32, 16], sk=[48, 48], H=4, D=64,
                kwargs=dict(window_size=(-1, 0)))


def cfg_full():
    return dict(seed=102, B=1, sq=[48], sk=[48], H=4, D=64,
                kwargs=dict(window_size=(-1, -1)))


def cfg_window():
    return dict(seed=103, B=1, sq=[48], sk=[48], H=4, D=64,
                kwargs=dict(window_size=(8, 0)))


def cfg_window_sym():
    return dict(seed=104, B=1, sq=[48], sk=[48], H=4, D=64,
                kwargs=dict(window_size=(2, 2)))


def cfg_bf16():
    return dict(seed=105, B=2, sq=[32, 16], sk=[48, 48], H=4, D=64,
                dtype=torch.bfloat16, kwargs=dict(window_size=(-1, 0)))


def cfg_hd128():
    return dict(seed=106, B=2, sq=[32, 16], sk=[48, 48], H=4, D=128,
                kwargs=dict(window_size=(-1, 0)))


def cfg_hd32():
    return dict(seed=107, B=2, sq=[32, 16], sk=[48, 48], H=4, D=32,
                kwargs=dict(window_size=(-1, 0)))


def cfg_ctx_tgt():
    # context/target structure — mask semantics pending reference verification;
    # included for oracle comparison once confirmed.
    return dict(seed=108, B=1, sq=[16], sk=[16], H=4, D=64,
                ctx=torch.tensor([6], dtype=torch.int32, device=DEV),
                tgt=torch.tensor([10], dtype=torch.int32, device=DEV),
                tgs=1,
                kwargs=dict(window_size=(-1, 0)))


def cfg_ctx_tgt_g2():
    return dict(seed=109, B=1, sq=[16], sk=[16], H=4, D=64,
                ctx=torch.tensor([6], dtype=torch.int32, device=DEV),
                tgt=torch.tensor([10], dtype=torch.int32, device=DEV),
                tgs=2,
                kwargs=dict(window_size=(-1, 0)))


def cfg_alpha():
    return dict(seed=110, B=1, sq=[24], sk=[24], H=2, D=64,
                kwargs=dict(window_size=(-1, 0), alpha=0.5))


def cfg_vdim():
    return dict(seed=111, B=1, sq=[16], sk=[16], H=2, D=64, DV=128,
                kwargs=dict(window_size=(-1, 0)))


def cfg_qkvpacked():
    # packed qkv requires equal q/k/v totals
    return dict(seed=112, B=2, sq=[32, 16], sk=[32, 16], H=4, D=64,
                packed=True, kwargs=dict(window_size=(-1, 0)))


def cfg_flash_full():
    return dict(seed=113, B=1, sq=[24], sk=[24], H=4, D=64,
                flash=True, flash_kwargs=dict(divideNs=1.0))


def cfg_flash_div2():
    return dict(seed=114, B=1, sq=[24], sk=[24], H=4, D=64,
                flash=True, flash_kwargs=dict(divideNs=2.0))


def cfg_flash_win():
    return dict(seed=115, B=1, sq=[24], sk=[24], H=4, D=64,
                flash=True, flash_kwargs=dict(window_size=(8, 0)))


def cfg_delta_ctx():
    # delta_q + context/target: reference applies end-aligned causal among
    # key targets (grouping not applied on the delta path)
    return dict(seed=116, B=1, sq=[8], sk=[16], H=4, D=64,
                ctx=torch.tensor([6], dtype=torch.int32, device=DEV),
                tgt=torch.tensor([2], dtype=torch.int32, device=DEV),
                tgs=1,
                kwargs=dict(window_size=(-1, 0)))


ALL_CASES = {
    "basic": cfg_basic,
    "full": cfg_full,
    "window": cfg_window,
    "window_sym": cfg_window_sym,
    "bf16": cfg_bf16,
    "hd128": cfg_hd128,
    "hd32": cfg_hd32,
    "ctx_tgt": cfg_ctx_tgt,
    "ctx_tgt_g2": cfg_ctx_tgt_g2,
    "alpha": cfg_alpha,
    "vdim": cfg_vdim,
    "qkvpacked": cfg_qkvpacked,
    "flash_full": cfg_flash_full,
    "flash_div2": cfg_flash_div2,
    "flash_win": cfg_flash_win,
    "delta_ctx": cfg_delta_ctx,
}


def run_case(name, hstu_attn):
    cfg = ALL_CASES[name]()
    q, k, v = make_inputs(cfg["seed"], cfg["B"], cfg["sq"], cfg["sk"],
                          cfg["H"], cfg.get("D", 64), cfg.get("DV"),
                          cfg.get("dtype", torch.float16))
    cu_q, cu_k = cu(cfg["sq"]), cu(cfg["sk"])
    max_sq, max_sk = max(cfg["sq"]), max(cfg["sk"])
    common = dict(
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=max_sq, max_seqlen_k=max_sk,
        num_contexts=cfg.get("ctx"), num_targets=cfg.get("tgt"),
        target_group_size=cfg.get("tgs", 1),
    )
    common.update(cfg.get("kwargs", {}))
    if cfg.get("flash"):
        q = q.clone().requires_grad_(True)
        k = k.clone().requires_grad_(True)
        v = v.clone().requires_grad_(True)
        fkw = dict(causal=False, window_size=(-1, -1))
        fkw.update(cfg["flash_kwargs"])
        out = hstu_attn.flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, max_sq, max_sk, **fkw)
        g = torch.ones_like(out) * 0.01
        out.backward(g)
        torch.cuda.synchronize()
        res = {"out": out.detach().float().cpu(),
               "dq": q.grad.float().cpu(), "dk": k.grad.float().cpu(),
               "dv": v.grad.float().cpu()}
        return res
    if cfg.get("packed"):
        qkv = torch.stack([q, k, v], dim=1).contiguous()
        out = hstu_attn.hstu_attn_qkvpacked_func(qkv, **common)
        grads = None
    else:
        q = q.clone().requires_grad_(True)
        k = k.clone().requires_grad_(True)
        v = v.clone().requires_grad_(True)
        out = hstu_attn.hstu_attn_varlen_func(q, k, v, **common)
        g = torch.ones_like(out) * 0.01
        out.backward(g)
        grads = (q.grad, k.grad, v.grad)
    torch.cuda.synchronize()
    res = {"out": out.detach().float().cpu()}
    if grads is not None:
        res["dq"] = grads[0].float().cpu()
        res["dk"] = grads[1].float().cpu()
        res["dv"] = grads[2].float().cpu()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--cases", default="all")
    args = ap.parse_args()
    import hstu_attn  # whatever package is installed in this interpreter
    print("hstu_attn from:", os.path.dirname(hstu_attn.__file__))
    cases = list(ALL_CASES) if args.cases == "all" else args.cases.split(",")
    os.makedirs(args.out, exist_ok=True)
    for name in cases:
        try:
            res = run_case(name, hstu_attn)
            path = os.path.join(args.out, f"{args.tag}_{name}.pt")
            torch.save(res, path)
            o = res["out"]
            print(f"  [ok] {name}: out{tuple(o.shape)} absmax={o.abs().max().item():.4f}"
                  + (" (with grads)" if "dq" in res else ""))
        except Exception as e:
            print(f"  [ERR] {name}: {str(e)[:200]}")
            torch.save({"error": str(e)}, os.path.join(args.out, f"{args.tag}_{name}.pt"))
    print("DUMP DONE:", args.out)


if __name__ == "__main__":
    main()
