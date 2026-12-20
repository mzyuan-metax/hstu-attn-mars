# HSTU varlen attention Triton kernels for Mars HTHPCC (hcTriton).
#
# Semantics (reverse-engineered from the vendor reference wheel, see AGENTS.md):
#   per batch b, per head h:
#     S      = (Q @ K^T) * alpha                      # [sq, sk], fp32
#     A      = silu(S) * mask / scaling_seqlen        # pointwise (no softmax!)
#     Out    = A @ V
#   mask:
#     - window mode (no num_contexts): query i attends key j with
#         i_pos = i + (seqlen_k - seqlen_q)           # end-aligned (delta_q)
#         j in [i_pos - window_left, i_pos + window_right]
#       (-1, -1) = full, (-1, 0) = causal.
#     - context/target mode (num_contexts given, window must be (-1, 0)):
#         context rows (i < n_ctx): attend all context cols (bidirectional)
#         target rows: attend context cols + (with num_targets) same-group
#         causal among targets (group size = target_group_size)
#
# hcTriton compatibility notes (Mars GPU, 64-lane warp):
#   - No softmax => no row max/sum reductions => no tl.sum/tl.max/shfl.sync.
#   - No tl.trans anywhere: transposed operands (K^T, V^T, Q^T, dO^T) are
#     loaded with strided pointers instead.
#   - fp32 accumulation everywhere; silu computed in fp32.
#   - Backward uses two tile-ownership kernels (dq over q-tiles, dk/dv over
#     k-tiles) => no atomics => deterministic.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _hstu_window_mask(i_idx, j_idx, shift, win_l, win_r):
    # i_idx: [M, 1] query positions; j_idx: [1, N] key positions.
    # Branch-free: win == -1 means "infinite" on that side.
    ip = i_idx + shift
    lower_ok = (j_idx >= ip - win_l) | (win_l < 0)
    upper_ok = (j_idx <= ip + win_r) | (win_r < 0)
    return lower_ok & upper_ok


@triton.jit
def _hstu_ctx_tgt_mask(i_idx, j_idx, n_ctx, n_key_ctx, tgs, shift, has_tgt, square):
    # i_idx: query positions; j_idx: key positions (any broadcastable shapes).
    # Key layout: [context: j < n_key_ctx][targets: rest]; n_key_ctx = seqlen_k - n_tgt.
    # Query layout: [context: i < n_ctx][targets: rest].
    # Context rows: bidirectional over the key context block.
    # Target rows: key context block + target block rule:
    #   square (seqlen_q == seqlen_k): within-group causal (group size = tgs)
    #   delta  (seqlen_q <  seqlen_k): end-aligned causal (grouping not applied,
    #                                  matches reference build behavior)
    ctx_col = j_idx < n_key_ctx
    row_ctx = i_idx < n_ctx
    m = row_ctx & ctx_col
    if has_tgt:
        gi = (i_idx - n_ctx) // tgs            # group id per query
        gj = (j_idx - n_key_ctx) // tgs        # group id per key
        same = gi == gj
        within_sq = same & (j_idx <= i_idx)    # within-group causal (incl. self)
        within_dl = j_idx <= i_idx + shift     # end-aligned causal
        within = tl.where(square, within_sq, within_dl)
        m = m | ((~row_ctx) & (ctx_col | within))
    else:
        m = m | ((~row_ctx) & ctx_col)
    return m


@triton.jit
def _hstu_fwd_kernel(
    Q, K, V, Out,
    CU_Q, CU_K,
    NUM_CTX, NUM_TGT,
    stride_qm, stride_qh,
    stride_kn, stride_kh,
    stride_vn, stride_vh,
    stride_om, stride_oh,
    H,
    alpha, scaling,
    win_l, win_r,
    tgs,
    HAS_CTX: tl.constexpr,
    HAS_TGT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DQ: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_zh = tl.program_id(1)
    z = pid_zh // H
    h = pid_zh % H

    q_start = tl.load(CU_Q + z)
    q_end = tl.load(CU_Q + z + 1)
    k_start = tl.load(CU_K + z)
    k_end = tl.load(CU_K + z + 1)
    seqlen_q = q_end - q_start
    seqlen_k = k_end - k_start

    if pid_m * BLOCK_M >= seqlen_q:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # [M] query pos in seq
    offs_dq = tl.arange(0, BLOCK_DQ)
    offs_dv = tl.arange(0, BLOCK_DV)

    q_ptrs = Q + (q_start + offs_m)[:, None] * stride_qm + h * stride_qh + offs_dq[None, :]
    q_mask = offs_m[:, None] < seqlen_q
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)        # [M, DQ]

    shift = seqlen_k - seqlen_q
    if HAS_CTX:
        n_ctx = tl.load(NUM_CTX + z)
        n_tgt = tl.load(NUM_TGT + z) if HAS_TGT else 0
        n_key_ctx = seqlen_k - n_tgt
        square = (seqlen_k == seqlen_q)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

    for start_n in range(0, seqlen_k, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)       # [N] key pos in seq
        kmask_n = offs_n[:, None] < seqlen_k           # [N, 1]

        # K^T tile [DQ, N] via strided load (no tl.trans)
        kt_ptrs = K + (k_start + offs_n)[None, :] * stride_kn + h * stride_kh + offs_dq[:, None]
        kt = tl.load(kt_ptrs, mask=kmask_n.T, other=0.0)
        s = tl.dot(q, kt) * alpha                      # [M, N] fp32

        if HAS_CTX:
            m = _hstu_ctx_tgt_mask(offs_m[:, None], offs_n[None, :], n_ctx, n_key_ctx, tgs, shift, HAS_TGT, square)
        else:
            m = _hstu_window_mask(offs_m[:, None], offs_n[None, :], shift, win_l, win_r)

        sig = tl.sigmoid(s)
        a = s * sig * m.to(tl.float32) / scaling       # silu(S) * mask / scaling

        v_ptrs = V + (k_start + offs_n)[:, None] * stride_vn + h * stride_vh + offs_dv[None, :]
        v = tl.load(v_ptrs, mask=kmask_n, other=0.0)   # [N, DV]
        acc += tl.dot(a.to(V.dtype.element_ty), v)     # fp32 accumulate

    o_ptrs = Out + (q_start + offs_m)[:, None] * stride_om + h * stride_oh + offs_dv[None, :]
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=q_mask)


@triton.jit
def _hstu_bwd_dq_kernel(
    Q, K, V, DOut, DQOut,
    CU_Q, CU_K,
    NUM_CTX, NUM_TGT,
    stride_qm, stride_qh,
    stride_kn, stride_kh,
    stride_vn, stride_vh,
    stride_dm, stride_dh,
    stride_om, stride_oh,
    H,
    alpha, scaling,
    win_l, win_r,
    tgs,
    HAS_CTX: tl.constexpr,
    HAS_TGT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DQ: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_zh = tl.program_id(1)
    z = pid_zh // H
    h = pid_zh % H

    q_start = tl.load(CU_Q + z)
    q_end = tl.load(CU_Q + z + 1)
    k_start = tl.load(CU_K + z)
    k_end = tl.load(CU_K + z + 1)
    seqlen_q = q_end - q_start
    seqlen_k = k_end - k_start

    if pid_m * BLOCK_M >= seqlen_q:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_dq = tl.arange(0, BLOCK_DQ)
    offs_dv = tl.arange(0, BLOCK_DV)
    q_mask = offs_m[:, None] < seqlen_q

    q_ptrs = Q + (q_start + offs_m)[:, None] * stride_qm + h * stride_qh + offs_dq[None, :]
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    do_ptrs = DOut + (q_start + offs_m)[:, None] * stride_dm + h * stride_dh + offs_dv[None, :]
    do = tl.load(do_ptrs, mask=q_mask, other=0.0)      # [M, DV]

    shift = seqlen_k - seqlen_q
    if HAS_CTX:
        n_ctx = tl.load(NUM_CTX + z)
        n_tgt = tl.load(NUM_TGT + z) if HAS_TGT else 0
        n_key_ctx = seqlen_k - n_tgt
        square = (seqlen_k == seqlen_q)

    acc = tl.zeros([BLOCK_M, BLOCK_DQ], dtype=tl.float32)

    for start_n in range(0, seqlen_k, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kmask_n = offs_n[:, None] < seqlen_k

        kt_ptrs = K + (k_start + offs_n)[None, :] * stride_kn + h * stride_kh + offs_dq[:, None]
        kt = tl.load(kt_ptrs, mask=kmask_n.T, other=0.0)       # [DQ, N]
        vt_ptrs = V + (k_start + offs_n)[None, :] * stride_vn + h * stride_vh + offs_dv[:, None]
        vt = tl.load(vt_ptrs, mask=kmask_n.T, other=0.0)       # [DV, N]
        k_ptrs = K + (k_start + offs_n)[:, None] * stride_kn + h * stride_kh + offs_dq[None, :]
        k = tl.load(k_ptrs, mask=kmask_n, other=0.0)           # [N, DQ]

        s = tl.dot(q, kt) * alpha                              # [M, N]
        if HAS_CTX:
            m = _hstu_ctx_tgt_mask(offs_m[:, None], offs_n[None, :], n_ctx, n_key_ctx, tgs, shift, HAS_TGT, square)
        else:
            m = _hstu_window_mask(offs_m[:, None], offs_n[None, :], shift, win_l, win_r)
        mf = m.to(tl.float32)

        sig = tl.sigmoid(s)
        silu_grad = sig * (1.0 + s * (1.0 - sig))              # silu'(S)
        # dS = (dO @ V^T) * silu'(S) * mask / scaling
        ds = tl.dot(do, vt) * silu_grad * mf / scaling         # [M, N]
        # dQ = dS @ K * alpha  (chain rule through S = alpha * QK^T)
        acc += tl.dot((ds * alpha).to(K.dtype.element_ty), k)

    dq_ptrs = DQOut + (q_start + offs_m)[:, None] * stride_om + h * stride_oh + offs_dq[None, :]
    tl.store(dq_ptrs, acc.to(DQOut.dtype.element_ty), mask=q_mask)


@triton.jit
def _hstu_bwd_dkdv_kernel(
    Q, K, V, DOut, DK, DV,
    CU_Q, CU_K,
    NUM_CTX, NUM_TGT,
    stride_qm, stride_qh,
    stride_kn, stride_kh,
    stride_vn, stride_vh,
    stride_dm, stride_dh,
    stride_om, stride_oh,
    H,
    alpha, scaling,
    win_l, win_r,
    tgs,
    HAS_CTX: tl.constexpr,
    HAS_TGT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DQ: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_zh = tl.program_id(1)
    z = pid_zh // H
    h = pid_zh % H

    q_start = tl.load(CU_Q + z)
    q_end = tl.load(CU_Q + z + 1)
    k_start = tl.load(CU_K + z)
    k_end = tl.load(CU_K + z + 1)
    seqlen_q = q_end - q_start
    seqlen_k = k_end - k_start

    if pid_n * BLOCK_N >= seqlen_k:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # [N] key pos
    offs_dq = tl.arange(0, BLOCK_DQ)
    offs_dv = tl.arange(0, BLOCK_DV)
    kmask_n = offs_n[:, None] < seqlen_k

    k_ptrs = K + (k_start + offs_n)[:, None] * stride_kn + h * stride_kh + offs_dq[None, :]
    k = tl.load(k_ptrs, mask=kmask_n, other=0.0)       # [N, DQ]
    v_ptrs = V + (k_start + offs_n)[:, None] * stride_vn + h * stride_vh + offs_dv[None, :]
    v = tl.load(v_ptrs, mask=kmask_n, other=0.0)       # [N, DV]

    shift = seqlen_k - seqlen_q
    if HAS_CTX:
        n_ctx = tl.load(NUM_CTX + z)
        n_tgt = tl.load(NUM_TGT + z) if HAS_TGT else 0
        n_key_ctx = seqlen_k - n_tgt
        square = (seqlen_k == seqlen_q)

    acc_dk = tl.zeros([BLOCK_N, BLOCK_DQ], dtype=tl.float32)
    acc_dv = tl.zeros([BLOCK_N, BLOCK_DV], dtype=tl.float32)

    for start_m in range(0, seqlen_q, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)       # [M] query pos
        q_mask_m = offs_m[:, None] < seqlen_q

        # Q^T [DQ, M] and dO^T [DV, M] via strided loads (no tl.trans)
        qt_ptrs = Q + (q_start + offs_m)[None, :] * stride_qm + h * stride_qh + offs_dq[:, None]
        qt = tl.load(qt_ptrs, mask=q_mask_m.T, other=0.0)
        dot_ptrs = DOut + (q_start + offs_m)[None, :] * stride_dm + h * stride_dh + offs_dv[:, None]
        do_t = tl.load(dot_ptrs, mask=q_mask_m.T, other=0.0)   # [DV, M]
        q_ptrs = Q + (q_start + offs_m)[:, None] * stride_qm + h * stride_qh + offs_dq[None, :]
        q = tl.load(q_ptrs, mask=q_mask_m, other=0.0)          # [M, DQ]
        do_ptrs = DOut + (q_start + offs_m)[:, None] * stride_dm + h * stride_dh + offs_dv[None, :]
        do = tl.load(do_ptrs, mask=q_mask_m, other=0.0)        # [M, DV]

        # S^T tile [N, M]
        st = tl.dot(k, qt) * alpha
        if HAS_CTX:
            # mask^T orientation: axis0 = key (j), axis1 = query (i)
            m_t = _hstu_ctx_tgt_mask(offs_m[None, :], offs_n[:, None], n_ctx, n_key_ctx, tgs, shift, HAS_TGT, square)
        else:
            m_t = _hstu_window_mask(offs_m[None, :], offs_n[:, None], shift, win_l, win_r)
        mf_t = m_t.to(tl.float32)

        sig_t = tl.sigmoid(st)
        silu_grad_t = sig_t * (1.0 + st * (1.0 - sig_t))
        a_t = st * sig_t * mf_t / scaling                 # [N, M] = A^T
        acc_dv += tl.dot(a_t.to(DOut.dtype.element_ty), do)  # dV += A^T @ dO

        # dS^T = (V @ dO^T) * silu'(S^T) * mask^T / scaling  [N, M]
        dst = tl.dot(v, do_t) * silu_grad_t * mf_t / scaling
        # dK = dS^T @ Q * alpha  (chain rule through S = alpha * QK^T)
        acc_dk += tl.dot((dst * alpha).to(Q.dtype.element_ty), q)

    dk_ptrs = DK + (k_start + offs_n)[:, None] * stride_om + h * stride_oh + offs_dq[None, :]
    tl.store(dk_ptrs, acc_dk.to(DK.dtype.element_ty), mask=kmask_n)
    dv_ptrs = DV + (k_start + offs_n)[:, None] * stride_om + h * stride_oh + offs_dv[None, :]
    tl.store(dv_ptrs, acc_dv.to(DV.dtype.element_ty), mask=kmask_n)


# ---------------------------------------------------------------------------
# Host launchers
#
# Shared-memory budget on this stack is 64KB/CTA. Per-iteration loads are
# double-buffered when num_stages >= 2, so tile sizes and stage counts are
# picked per head dim to stay within budget (measured on real hardware):
#   head dim <= 32 : 64x64 tiles, num_stages=2
#   head dim == 64 : 64x64 tiles, num_stages=1
#   head dim ==128 : 64x32 (fwd/dq) / 32x32 (dkdv), num_stages=1
#   head dim ==256 : 32x32 (fwd) / 16x16 (dq, dkdv), num_stages=1
# ---------------------------------------------------------------------------

_NUM_WARPS = 4


def _cfg_fwd(D):
    if D <= 64:
        return 64, 64, 2
    if D <= 128:
        return 64, 32, 1
    return 32, 32, 1


def _cfg_dq(D):
    if D <= 32:
        return 64, 64, 2
    if D <= 64:
        return 64, 64, 1
    if D <= 128:
        return 64, 32, 1
    return 16, 16, 1


def _cfg_dkdv(D):
    if D <= 32:
        return 64, 64, 2
    if D <= 64:
        return 64, 64, 1
    if D <= 128:
        return 32, 32, 1
    return 16, 16, 1


def _check_dims(head_dim_q, head_dim_v):
    for d in (head_dim_q, head_dim_v):
        if d < 16 or (d & (d - 1)) != 0:
            raise ValueError(f"headdim must be a power of 2 >= 16, got {d}")


def hstu_fwd_impl(
    q, k, v,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    scaling_seqlen,
    num_contexts, num_targets, target_group_size,
    window_size, alpha,
):
    total_q, H, DQ = q.shape
    _, _, DV = v.shape
    _check_dims(DQ, DV)
    out = torch.empty((total_q, H, DV), dtype=q.dtype, device=q.device)
    if total_q == 0:
        return out
    Z = cu_seqlens_q.numel() - 1
    has_ctx = num_contexts is not None
    has_tgt = has_ctx and num_targets is not None
    bm, bn, stages = _cfg_fwd(max(DQ, DV))
    grid = (triton.cdiv(max_seqlen_q, bm), Z * H)
    _hstu_fwd_kernel[grid](
        q, k, v, out,
        cu_seqlens_q, cu_seqlens_k,
        num_contexts if has_ctx else q, num_targets if has_tgt else q,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        H,
        float(alpha), float(scaling_seqlen),
        int(window_size[0]), int(window_size[1]),
        int(target_group_size),
        HAS_CTX=has_ctx, HAS_TGT=has_tgt,
        BLOCK_M=bm, BLOCK_N=bn,
        BLOCK_DQ=DQ, BLOCK_DV=DV,
        num_warps=_NUM_WARPS, num_stages=stages,
    )
    return out


def hstu_bwd_impl(
    dout, q, k, v,
    cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k,
    scaling_seqlen,
    num_contexts, num_targets, target_group_size,
    window_size, alpha,
):
    total_q, H, DQ = q.shape
    DV = v.shape[2]
    _check_dims(DQ, DV)
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    total_k = k.shape[0]
    if total_q == 0 or total_k == 0:
        return dq, dk, dv
    Z = cu_seqlens_q.numel() - 1
    has_ctx = num_contexts is not None
    has_tgt = has_ctx and num_targets is not None
    dm, dn, dstages = _cfg_dq(max(DQ, DV))
    km, kn, kstages = _cfg_dkdv(max(DQ, DV))
    grid_q = (triton.cdiv(max_seqlen_q, dm), Z * H)
    grid_k = (triton.cdiv(max_seqlen_k, kn), Z * H)
    _hstu_bwd_dq_kernel[grid_q](
        q, k, v, dout, dq,
        cu_seqlens_q, cu_seqlens_k,
        num_contexts if has_ctx else q, num_targets if has_tgt else q,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        dout.stride(0), dout.stride(1),
        dq.stride(0), dq.stride(1),
        H,
        float(alpha), float(scaling_seqlen),
        int(window_size[0]), int(window_size[1]),
        int(target_group_size),
        HAS_CTX=has_ctx, HAS_TGT=has_tgt,
        BLOCK_M=dm, BLOCK_N=dn,
        BLOCK_DQ=DQ, BLOCK_DV=DV,
        num_warps=_NUM_WARPS, num_stages=dstages,
    )
    _hstu_bwd_dkdv_kernel[grid_k](
        q, k, v, dout, dk, dv,
        cu_seqlens_q, cu_seqlens_k,
        num_contexts if has_ctx else q, num_targets if has_tgt else q,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        dout.stride(0), dout.stride(1),
        dk.stride(0), dk.stride(1),
        H,
        float(alpha), float(scaling_seqlen),
        int(window_size[0]), int(window_size[1]),
        int(target_group_size),
        HAS_CTX=has_ctx, HAS_TGT=has_tgt,
        BLOCK_M=km, BLOCK_N=kn,
        BLOCK_DQ=DQ, BLOCK_DV=DV,
        num_warps=_NUM_WARPS, num_stages=kstages,
    )
    return dq, dk, dv
