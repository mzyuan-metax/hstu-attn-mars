# Pure-PyTorch reference for HSTU varlen attention (CPU/GPU capable).
#
# This is the semantics ground truth for the Mars HTHPCC port, mirroring the
# reference implementation contract (see AGENTS.md for provenance):
#   S   = (Q @ K^T) * alpha
#   A   = silu(S) * mask / scaling_seqlen
#   Out = A @ V
# No softmax, no row normalization (pointwise aggregated attention).
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def build_window_mask(
    seqlen_q: int,
    seqlen_k: int,
    window_size: Tuple[int, int],
    device,
) -> torch.Tensor:
    """[seqlen_q, seqlen_k] bool. Query i end-aligned to key position
    i + (seqlen_k - seqlen_q); window (left, right); -1 = infinite."""
    win_l, win_r = window_size
    i = torch.arange(seqlen_q, device=device).view(-1, 1)
    j = torch.arange(seqlen_k, device=device).view(1, -1)
    ip = i + (seqlen_k - seqlen_q)
    lower_ok = (j >= ip - win_l) if win_l >= 0 else torch.ones_like(j >= ip)
    upper_ok = (j <= ip + win_r) if win_r >= 0 else torch.ones_like(j <= ip)
    return lower_ok & upper_ok


def build_ctx_tgt_mask(
    seqlen_q: int,
    seqlen_k: int,
    num_contexts: int,
    num_targets: Optional[int],
    target_group_size: int,
    device,
) -> torch.Tensor:
    """[seqlen_q, seqlen_k] bool for context/target structure.

    Key layout: [context: j < seqlen_k - num_targets][targets: rest].
    Query layout: [context: i < num_contexts][targets: rest].

    - context rows (i < num_contexts): attend the whole key context block
      (bidirectional within context).
    - target rows: attend the key context block; for the key target block:
      square sequences (seqlen_q == seqlen_k): within-group causal, group
      size = target_group_size; delta sequences (seqlen_q < seqlen_k):
      end-aligned causal (grouping not applied — matches the reference
      build's measured behavior).
    """
    shift = seqlen_k - seqlen_q
    square = (seqlen_q == seqlen_k)
    n_key_ctx = seqlen_k - (num_targets if num_targets is not None else 0)
    i = torch.arange(seqlen_q, device=device).view(-1, 1)
    j = torch.arange(seqlen_k, device=device).view(1, -1)
    ctx_col = j < n_key_ctx
    row_ctx = i < num_contexts
    m = row_ctx & ctx_col
    if num_targets is not None:
        gi = (i - num_contexts) // target_group_size
        gj = (j - n_key_ctx) // target_group_size
        same = gi == gj
        within_sq = same & (j <= i)
        within_dl = j <= i + shift
        within = torch.where(torch.as_tensor(square, device=device), within_sq, within_dl)
        m = m | ((~row_ctx) & (ctx_col | within))
    else:
        m = m | ((~row_ctx) & ctx_col)
    return m


def hstu_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_contexts: Optional[torch.Tensor] = None,
    num_targets: Optional[torch.Tensor] = None,
    target_group_size: int = 1,
    window_size: Tuple[int, int] = (-1, -1),
    alpha: float = 1.0,
    scaling_seqlen: Optional[float] = None,
) -> torch.Tensor:
    """Reference HSTU varlen attention. fp32 compute regardless of input dtype.

    q: (total_q, H, DQ); k: (total_k, H, DQ); v: (total_k, H, DV).
    Returns (total_q, H, DV) in q.dtype.
    """
    if scaling_seqlen is None:
        scaling_seqlen = float(max_seqlen_q)
    total_q, H, _ = q.shape
    DV = v.shape[2]
    out = torch.zeros((total_q, H, DV), dtype=torch.float32, device=q.device)
    Z = cu_seqlens_q.numel() - 1
    for b in range(Z):
        qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        ks, ke = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
        sq, sk = qe - qs, ke - ks
        if sq == 0 or sk == 0:
            continue
        Q = q[qs:qe].float()
        K = k[ks:ke].float()
        V = v[ks:ke].float()
        S = torch.einsum("qhd,khd->hqk", Q, K) * alpha  # [H, sq, sk]
        if num_contexts is not None:
            m = build_ctx_tgt_mask(
                sq, sk,
                int(num_contexts[b]),
                int(num_targets[b]) if num_targets is not None else None,
                target_group_size, q.device,
            )
        else:
            m = build_window_mask(sq, sk, window_size, q.device)
        A = F.silu(S) * m.unsqueeze(0).float() / float(scaling_seqlen)
        out[qs:qe] = torch.einsum("hqk,khd->qhd", A, V)
    return out.to(q.dtype)


def hstu_attn_grad_ref(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_contexts: Optional[torch.Tensor] = None,
    num_targets: Optional[torch.Tensor] = None,
    target_group_size: int = 1,
    window_size: Tuple[int, int] = (-1, -1),
    alpha: float = 1.0,
    scaling_seqlen: Optional[float] = None,
):
    """Analytic gradients of hstu_attn_ref (fp32). Returns dq, dk, dv."""
    if scaling_seqlen is None:
        scaling_seqlen = float(max_seqlen_q)
    total_q, H, DQ = q.shape
    total_k = k.shape[0]
    DV = v.shape[2]
    dq = torch.zeros((total_q, H, DQ), dtype=torch.float32, device=q.device)
    dk = torch.zeros((total_k, H, DQ), dtype=torch.float32, device=q.device)
    dv = torch.zeros((total_k, H, DV), dtype=torch.float32, device=q.device)
    Z = cu_seqlens_q.numel() - 1
    for b in range(Z):
        qs, qe = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        ks, ke = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
        sq, sk = qe - qs, ke - ks
        if sq == 0 or sk == 0:
            continue
        Q = q[qs:qe].float().requires_grad_(True)
        K = k[ks:ke].float().requires_grad_(True)
        V = v[ks:ke].float().requires_grad_(True)
        S = torch.einsum("qhd,khd->hqk", Q, K) * alpha
        if num_contexts is not None:
            m = build_ctx_tgt_mask(
                sq, sk,
                int(num_contexts[b]),
                int(num_targets[b]) if num_targets is not None else None,
                target_group_size, q.device,
            )
        else:
            m = build_window_mask(sq, sk, window_size, q.device)
        A = F.silu(S) * m.unsqueeze(0).float() / float(scaling_seqlen)
        O = torch.einsum("hqk,khd->qhd", A, V)
        O.backward(dout[qs:qe].float())
        dq[qs:qe] = Q.grad
        dk[ks:ke] = K.grad
        dv[ks:ke] = V.grad
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)