# SPDX-License-Identifier: Apache-2.0
"""HSTU attention for Mars HTHPCC (hcTriton backend).

Hierarchical Sequential Transduction Unit (HSTU) pointwise attention for
generative recommendation: silu-activated, non-normalized attention with
context/target masking, relative window control and varlen (jagged) batching.
"""

__version__ = "1.0"

from .hstu_attn_interface import (
    hstu_attn_qkvpacked_func,
    hstu_attn_varlen_func,
    flash_attn_varlen_func,
)
from .reference import hstu_attn_ref, hstu_attn_grad_ref

__all__ = [
    "hstu_attn_varlen_func",
    "hstu_attn_qkvpacked_func",
    "flash_attn_varlen_func",
    "hstu_attn_ref",
    "hstu_attn_grad_ref",
]