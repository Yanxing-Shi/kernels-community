"""Composable Kernel SpargeAttention kernels for AMD ROCm (compiled HIP).

Training-free block-sparse attention (`SpargeAttn <https://github.com/thu-ml/SpargeAttn>`_)
implemented with ck_tile, packaged as a self-contained Hugging Face Hub kernel.
"""

from .sparge import (
    sparge_attn,
    sparge_sage_attn,
    spas_sage2_attn_meansim_cuda,
    spas_sage2_attn_meansim_topk_cuda,
)

__kernel_metadata__ = {
    "license": "mit",
}

__all__ = [
    "__kernel_metadata__",
    "sparge_attn",
    "sparge_sage_attn",
    "spas_sage2_attn_meansim_cuda",
    "spas_sage2_attn_meansim_topk_cuda",
]
