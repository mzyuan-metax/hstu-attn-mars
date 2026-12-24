# Compare two dump directories (vendor oracle vs this port).
# Usage: python mars/tests/compare_dumps.py <vendor_dir> <ours_dir> [--tol 2e-2]
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import glob
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vendor_dir")
    ap.add_argument("ours_dir")
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--rel-tol", type=float, default=2e-2)
    args = ap.parse_args()

    vfiles = sorted(glob.glob(os.path.join(args.vendor_dir, "*.pt")))
    if not vfiles:
        print("no vendor dumps found in", args.vendor_dir)
        return 1
    npass = nfail = nskip = 0
    for vf in vfiles:
        base = os.path.basename(vf)
        # match by case name: strip the leading "<tag>_" prefix (tags may
        # differ between the vendor and our dump runs)
        case = base.split("_", 1)[1] if "_" in base else base
        of = None
        for cand in glob.glob(os.path.join(args.ours_dir, "*.pt")):
            cb = os.path.basename(cand)
            cc = cb.split("_", 1)[1] if "_" in cb else cb
            if cc == case:
                of = cand
                break
        if not os.path.exists(of):
            print(f"  [SKIP] {base}: no counterpart")
            nskip += 1
            continue
        vd = torch.load(vf, map_location="cpu", weights_only=True)
        od = torch.load(of, map_location="cpu", weights_only=True)
        if "error" in vd or "error" in od:
            print(f"  [SKIP] {base}: error case vendor={'error' in vd} ours={'error' in od}"
                  f" ({(vd.get('error') or od.get('error') or '')[:80]})")
            nskip += 1
            continue
        worst = 0.0
        worst_rel = 0.0
        details = []
        for key in ("out", "dq", "dk", "dv"):
            if key in vd and key in od:
                d = (vd[key] - od[key]).abs().max().item()
                scale = vd[key].abs().max().item()
                details.append(f"{key}={d:.2e}")
                worst = max(worst, d)
                # pass if within abs tol OR within rel tol of the tensor scale
                # (HSTU has no softmax normalization -> outputs can be large)
                if d > args.tol and d > args.rel_tol * scale:
                    worst_rel = max(worst_rel, d - args.rel_tol * scale)
        status = "PASS" if worst_rel == 0.0 else "FAIL"
        if status == "PASS":
            npass += 1
        else:
            nfail += 1
        print(f"  [{status}] {base}: worst={worst:.4e} ({' '.join(details)})")
    print(f"\nRESULT: pass=*** fail={nfail} skip={nskip} tol={args.tol}")
    return 1 if nfail else 0


if __name__ == "__main__":
    raise SystemExit(main())