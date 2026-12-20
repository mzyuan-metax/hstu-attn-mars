# HSTU attention public interface for Mars HTHPCC.
#
# API surface mirrors the reference HSTU attention package contract
# (varlen / qkvpacked entry points, validation semantics, error messages).
# Backend: hcTriton varlen kernels (see kernels.py); semantics ground truth
# in reference.py.
#
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, Tuple

import torch

from .kernels import hstu_fwd_impl, hstu_bwd_impl


def _validate_varlen_args(
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_contexts,
    num_targets,
    target_group_size: int,
    window_size: Tuple[int, int],
    rab,
    has_drab: bool,
):
    if has_drab and rab is None:
        raise ValueError(
            "AssertError: rab is None, but has_drab is True, is not allowed in backward"
        )
    if num_contexts is not None and window_size != (-1, 0):
        raise ValueError(
            "AssertError: context is True and causal is not True, this is undefined behavior"
        )
    if num_targets is not None and window_size != (-1, 0):
        raise ValueError(
            "AssertError: target is True and causal is not True, this is undefined behavior"
        )
    if num_targets is None and target_group_size < 1:
        raise ValueError(
            "AssertError: target_group_size should be greater than 0 when target is True"
        )
    if max_seqlen_q > max_seqlen_k:
        raise ValueError(
            "AssertError: seq_len_q >= seq_len_k, this is undefined behavior"
        )


class HstuAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scaling_seqlen,
        num_contexts,
        num_targets,
        target_group_size,
        window_size,
        alpha,
        rab,
        has_drab,
        func,
        kv_cache,
        page_offsets,
        page_ids,
        last_page_lens,
        cu_seqlens_t,
    ):
        assert q.dim() == 3, "q shape should be (L, num_heads, head_dim)"
        assert k.dim() == 3, "k shape should be (L, num_heads, head_dim)"
        assert v.dim() == 3, "v shape should be (L, num_heads, hidden_dim)"
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"hstu_attn supports fp16/bf16 inputs, got {q.dtype}"
            )
        num_heads = q.size(1)
        head_dim = q.size(2)
        out = hstu_fwd_impl(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            scaling_seqlen,
            num_contexts, num_targets, target_group_size,
            window_size, alpha,
        )
        ctx.save_for_backward(
            q, k, v, cu_seqlens_q, cu_seqlens_k, num_contexts, num_targets,
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.scaling_seqlen = scaling_seqlen
        ctx.target_group_size = target_group_size
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.alpha = alpha
        ctx.window_size = window_size
        P = out[:, :, :head_dim].reshape(-1, num_heads * head_dim)
        return P.view(-1, num_heads, head_dim)

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q, k, v, cu_seqlens_q, cu_seqlens_k, num_contexts, num_targets,
        ) = ctx.saved_tensors
        num_heads, head_dim = ctx.num_heads, ctx.head_dim
        # output may be sliced to head_dim channels (v may be wider); the
        # dropped channels carry zero gradient — pad dout back to v's width.
        dv_dim = v.shape[2]
        if dout.shape[2] < dv_dim:
            pad = torch.zeros(
                dout.shape[0], dout.shape[1], dv_dim - dout.shape[2],
                dtype=dout.dtype, device=dout.device,
            )
            dout = torch.cat([dout, pad], dim=2)
        dq, dk, dv = hstu_bwd_impl(
            dout.contiguous(), q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            ctx.max_seqlen_q, ctx.max_seqlen_k,
            ctx.scaling_seqlen,
            num_contexts, num_targets, ctx.target_group_size,
            ctx.window_size, ctx.alpha,
        )
        return (
            dq, dk, dv,
            None, None, None, None, None,
            None, None, None,
            None, None, None, None, None,
            None, None, None, None, None,
        )


def hstu_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    num_contexts=None,
    num_targets=None,
    target_group_size=1,
    window_size=(-1, -1),
    alpha=1.0,
    rab=None,
    has_drab=False,
    kv_cache=None,
    page_offsets=None,
    page_ids=None,
    last_page_lens=None,
    cu_seqlens_t=None,
    func=None,
    scaling_seqlen=-1,
):
    """HSTU varlen attention (pointwise silu attention, no softmax).

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query
           tokens in the batch.
        k: (total_k, nheads_k, headdim), where total_k = total number of key
           tokens in the batch. nheads should equal nheads_k.
        v: (total_k, nheads_k, hdimv), value tokens; hdimv >= headdim supported
           (output is sliced to the first headdim channels).
        cu_seqlens_q: (batch_size + 1,), torch.int32, cumulative query lengths.
        cu_seqlens_k: (batch_size + 1,), torch.int32, cumulative key lengths.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key/value sequence length in the batch.
        num_contexts: (batch_size,). Number of context tokens in each batch.
        num_targets: (batch_size,). Number of target tokens in each batch.
        target_group_size: int. Number of target tokens in each group.
        window_size: (left, right). If not (-1, -1), implements sliding window
           local attention. If (-1, 0), implements causal attention. Query
           positions are end-aligned to key positions when seqlen_q < seqlen_k.
        alpha: float. Scaling factor applied to Q @ K^T before the pointwise
           nonlinearity.
        rab: relative attention bias — NOT supported by this build (mirrors
           the reference build, which reports has_rab unsupported).
        has_drab: bool. Whether the (unsupported) dynamic rab path is used.
        kv_cache/page_offsets/page_ids/last_page_lens/cu_seqlens_t: paged
           inference path — not supported by this port (see AGENTS.md).
        func: custom pointwise function hook — not supported by this port.
        scaling_seqlen: int. Sequence length used to scale the attention
           output; -1 means max_seqlen_q.

    Returns:
        out: (total_q, nheads, headdim).
    """
    if q.size(1) != k.size(1):
        raise ValueError(
            "nheads_k must equal nheads (grouped-query attention is not "
            "supported by this port)"
        )
    if v.size(2) != q.size(2):
        raise ValueError(
            "v must have shape (total_k, num_heads_k, head_size)"
        )
    if rab is not None:
        raise ValueError("This hstu attention build does not support has_rab.")
    if kv_cache is not None or page_offsets is not None or page_ids is not None \
            or last_page_lens is not None or cu_seqlens_t is not None:
        raise NotImplementedError(
            "paged kv-cache inference path is not supported by this port"
        )
    if func is not None:
        raise NotImplementedError("custom func hook is not supported by this port")
    _validate_varlen_args(
        max_seqlen_q, max_seqlen_k,
        num_contexts, num_targets, target_group_size,
        window_size, rab, has_drab,
    )
    if scaling_seqlen == -1:
        scaling_seqlen = max_seqlen_q

    return HstuAttnVarlenFunc.apply(
        q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        scaling_seqlen,
        num_contexts, num_targets, target_group_size,
        window_size, alpha, rab, has_drab, func,
        kv_cache, page_offsets, page_ids, last_page_lens, cu_seqlens_t,
    )


class HstuAttnQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scaling_seqlen,
        num_contexts,
        num_targets,
        target_group_size,
        window_size,
        alpha,
        rab,
        has_drab,
        func,
    ):
        q = qkv[:, 0, :, :]
        k = qkv[:, 1, :, :]
        v = qkv[:, 2, :, :]
        out = hstu_fwd_impl(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            scaling_seqlen,
            num_contexts, num_targets, target_group_size,
            window_size, alpha,
        )
        num_heads = q.size(1)
        head_dim = q.size(2)
        ctx.save_for_backward(
            q, k, v, cu_seqlens_q, cu_seqlens_k, num_contexts, num_targets,
        )
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.scaling_seqlen = scaling_seqlen
        ctx.target_group_size = target_group_size
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.alpha = alpha
        ctx.window_size = window_size
        P = out[:, :, :head_dim].reshape(-1, num_heads * head_dim)
        return P.view(-1, num_heads, head_dim)

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q, k, v, cu_seqlens_q, cu_seqlens_k, num_contexts, num_targets,
        ) = ctx.saved_tensors
        num_heads, head_dim = ctx.num_heads, ctx.head_dim
        # output may be sliced to head_dim channels (v may be wider); the
        # dropped channels carry zero gradient — pad dout back to v's width.
        dv_dim = v.shape[2]
        if dout.shape[2] < dv_dim:
            pad = torch.zeros(
                dout.shape[0], dout.shape[1], dv_dim - dout.shape[2],
                dtype=dout.dtype, device=dout.device,
            )
            dout = torch.cat([dout, pad], dim=2)
        dq, dk, dv = hstu_bwd_impl(
            dout.contiguous(), q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            ctx.max_seqlen_q, ctx.max_seqlen_k,
            ctx.scaling_seqlen,
            num_contexts, num_targets, ctx.target_group_size,
            ctx.window_size, ctx.alpha,
        )
        dqkv = torch.stack([dq, dk, dv], dim=1)
        return (
            dqkv,
            None, None, None, None, None,
            None, None, None,
            None, None, None, None, None,
        )


def hstu_attn_qkvpacked_func(
    qkv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    num_contexts=None,
    num_targets=None,
    target_group_size=1,
    window_size=(-1, -1),
    alpha=1.0,
    rab=None,
    has_drab=False,
    func=None,
    scaling_seqlen=-1,
):
    """HSTU attention with packed qkv input.

    Arguments:
        qkv: (total, 3, nheads, headdim).
        (remaining arguments as in hstu_attn_varlen_func)

    Returns:
        out: (total, nheads, headdim).
    """
    if qkv.size(1) != 3:
        raise ValueError("qkv must have shape (total, 3, nheads, headdim)")
    if rab is not None:
        raise ValueError("This hstu attention build does not support has_rab.")
    if func is not None:
        raise NotImplementedError("custom func hook is not supported by this port")
    _validate_varlen_args(
        max_seqlen_q, max_seqlen_k,
        num_contexts, num_targets, target_group_size,
        window_size, rab, has_drab,
    )
    if scaling_seqlen == -1:
        scaling_seqlen = max_seqlen_q

    return HstuAttnQKVPackedFunc.apply(
        qkv,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        scaling_seqlen,
        num_contexts, num_targets, target_group_size,
        window_size, alpha, rab, has_drab, func,
    )


class FlashAttnVarlenFunc(torch.autograd.Function):
    """Flash-style varlen path (jagged_mask=None).

    Semantics verified against the reference build:
      out = silu(Q @ K^T) @ V / divideNs, window band mask applied when
      window_size != (-1, -1); the `causal` flag is a no-op on this path
      (the reference build ignores it when jagged_mask is None).
    """

    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q, max_seqlen_k, divideNs, window_size):
        out = hstu_fwd_impl(
            q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, max_seqlen_k,
            float(divideNs),
            None, None, 1,
            window_size, 1.0,
        )
        ctx.save_for_backward(q, k, v, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.divideNs = float(divideNs)
        ctx.window_size = window_size
        return out

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        dq, dk, dv = hstu_bwd_impl(
            dout.contiguous(), q, k, v,
            cu_seqlens_q, cu_seqlens_k,
            ctx.max_seqlen_q, ctx.max_seqlen_k,
            ctx.divideNs,
            None, None, 1,
            ctx.window_size, 1.0,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    jagged_mask=None,
    jagged_mask_len=None,
    divideNs=1.0,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
):
    """Flash-style varlen attention (jagged_mask=None path).

    Arguments mirror the reference package. Verified semantics (reference
    build, fp16): out = silu(Q @ K^T) @ V / divideNs with the window band
    mask; `causal` is ignored on this path (reference behavior), and
    `jagged_mask != None` is not supported by this port.

    Returns:
        out: (total_q, nheads, headdim).
    """
    if jagged_mask is not None or jagged_mask_len is not None:
        raise NotImplementedError(
            "flash_attn_varlen_func with an explicit jagged_mask is not "
            "supported by this port; see AGENTS.md known limitations"
        )
    if q.size(1) != k.size(1):
        raise ValueError(
            "nheads_k must equal nheads (grouped-query attention is not "
            "supported by this port)"
        )
    if v.size(2) != q.size(2):
        raise ValueError(
            "v must have shape (total_k, num_heads_k, head_size)"
        )
    return FlashAttnVarlenFunc.apply(
        q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        float(divideNs), window_size,
    )