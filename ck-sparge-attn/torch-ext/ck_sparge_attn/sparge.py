"""SpargeAttention entry points backed by Composable Kernel (ck_tile) for AMD ROCm.

SpargeAttention predicts a block-sparse attention mask at run time from pooled
Q/K blocks and skips the K/V blocks it does not select. Two variants are
exposed:

* :func:`sparge_attn` keeps Q/K/V in fp16/bf16.
* :func:`sparge_sage_attn` additionally runs the selected blocks on quantized
  MFMA (INT8 or FP8 Q/K, V in per-channel FP8 or left unquantized),
  SageAttention style. It needs gfx950 (MI350 series).

Both are approximate: validate output quality against dense attention before
relying on a given ``topk``.
"""

from typing import Optional, Tuple, Union

import torch
from torch import Tensor

from ._ops import ops

_LAYOUTS = ("NHD", "HND")
_QK_DTYPES = ("int8", "fp8")
_SAGE_Q_BLOCK_TOKENS = (128, 256)
_SAGE_K_BLOCK_TOKENS = (64,)


def _to_nhd(t: Tensor, tensor_layout: str) -> Tensor:
    # The kernels take [batch, seqlen, heads, headdim] with arbitrary strides, so
    # an HND tensor is passed as a transposed view rather than copied.
    return t if tensor_layout == "NHD" else t.transpose(1, 2)


def _select(topk: Optional[float], cdfthreshd: Optional[float]) -> Tuple[float, float]:
    if (topk is None) == (cdfthreshd is None):
        raise ValueError("Exactly one of topk and cdfthreshd must be set.")
    value = topk if topk is not None else cdfthreshd
    if not 0.0 < value <= 1.0:
        name = "topk" if topk is not None else "cdfthreshd"
        raise ValueError(f"{name} must be in (0, 1], got {value}.")
    return (float(topk), 0.0) if topk is not None else (0.0, float(cdfthreshd))


def _check(q: Tensor, k: Tensor, v: Tensor, tensor_layout: str, dropout_p: float, attn_mask) -> None:
    if tensor_layout not in _LAYOUTS:
        raise ValueError(f"tensor_layout must be one of {_LAYOUTS}, got {tensor_layout!r}.")
    if attn_mask is not None:
        raise ValueError("attn_mask is not supported; use is_causal for causal attention.")
    if dropout_p != 0.0:
        raise ValueError("dropout is not supported.")
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k and v must be 4-dimensional.")


def _finish(out: Tensor, sparsity: Tensor, tensor_layout: str, return_sparsity: bool):
    out = out if tensor_layout == "NHD" else out.transpose(1, 2)
    return (out, sparsity.item()) if return_sparsity else out


def sparge_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    simthreshd1: float = -0.1,
    cdfthreshd: Optional[float] = None,
    topk: Optional[float] = 0.5,
    pvthreshd: float = 50.0,
    attention_sink: bool = False,
    tensor_layout: str = "HND",
    return_sparsity: bool = False,
) -> Union[Tensor, Tuple[Tensor, float]]:
    """Block-sparse attention in fp16/bf16.

    Args:
        q, k, v: ``[batch, heads, seqlen, 128]`` (``tensor_layout="HND"``) or
            ``[batch, seqlen, heads, 128]`` (``"NHD"``); float16 or bfloat16.
            ``k``/``v`` may have fewer heads than ``q`` (GQA).
        is_causal: top-left causal mask; requires ``seqlen_q == seqlen_k``.
        scale: softmax scale, default ``1 / sqrt(headdim)``.
        simthreshd1: block self-similarity threshold. Q blocks below it attend
            to every K block and K blocks below it are always kept. ``<= 0``
            disables the gate so ``topk`` / ``cdfthreshd`` alone decide.
        cdfthreshd: keep the highest scoring K blocks until their cumulative
            pooled-attention probability reaches this value.
        topk: fraction of K blocks kept per Q block. Exactly one of ``topk``
            and ``cdfthreshd`` must be set.
        pvthreshd: skip a block's P·V update when its row maximum is this many
            log2 units below the running maximum. ``0`` disables the check.
        attention_sink: always keep the first K block.
        return_sparsity: also return the realised fraction of skipped K blocks
            (forces a device synchronisation).
    """
    _check(q, k, v, tensor_layout, dropout_p, attn_mask)
    topk_, cdf_ = _select(topk, cdfthreshd)
    out, sparsity = ops.sparge_fwd(
        _to_nhd(q, tensor_layout),
        _to_nhd(k, tensor_layout),
        _to_nhd(v, tensor_layout),
        None,
        0.0 if scale is None else float(scale),
        bool(is_causal),
        topk_,
        cdf_,
        float(simthreshd1),
        float(pvthreshd),
        bool(attention_sink),
        bool(return_sparsity),
    )
    return _finish(out, sparsity, tensor_layout, return_sparsity)


def sparge_sage_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    smooth_k: bool = True,
    simthreshd1: float = -0.1,
    cdfthreshd: Optional[float] = None,
    topk: Optional[float] = 0.5,
    pvthreshd: float = 50.0,
    attention_sink: bool = False,
    tensor_layout: str = "HND",
    qk_dtype: str = "int8",
    q_block_tokens: int = 128,
    k_block_tokens: int = 64,
    quantize_v: bool = True,
    return_sparsity: bool = False,
) -> Union[Tensor, Tuple[Tensor, float]]:
    """Block-sparse attention on quantized Q/K (gfx950).

    Same arguments as :func:`sparge_attn`, plus:

    Args:
        smooth_k: subtract the per-channel mean of K before quantizing it.
        qk_dtype: ``"int8"`` or ``"fp8"`` quantization for Q and K. ``"fp8"``
            requires ``quantize_v=True``.
        q_block_tokens: tokens per Q block of the predicted mask, 128 or 256.
            256 requires the similarity gate off (``simthreshd1 <= 0``).
        k_block_tokens: tokens per K block of the predicted mask, 64.
        quantize_v: quantize V to per-channel FP8 (bfloat16 inputs only). When
            false V stays in the input dtype, float16 or bfloat16.
    """
    _check(q, k, v, tensor_layout, dropout_p, attn_mask)
    if qk_dtype not in _QK_DTYPES:
        raise ValueError(f"qk_dtype must be one of {_QK_DTYPES}, got {qk_dtype!r}.")
    if q_block_tokens not in _SAGE_Q_BLOCK_TOKENS:
        raise ValueError(f"q_block_tokens must be one of {_SAGE_Q_BLOCK_TOKENS}, got {q_block_tokens!r}.")
    if k_block_tokens not in _SAGE_K_BLOCK_TOKENS:
        raise ValueError(f"k_block_tokens must be one of {_SAGE_K_BLOCK_TOKENS}, got {k_block_tokens!r}.")
    if q_block_tokens != 128 and simthreshd1 > 0:
        raise ValueError("q_block_tokens=256 requires simthreshd1 <= 0.")
    if qk_dtype == "fp8" and not quantize_v:
        raise ValueError('qk_dtype="fp8" requires quantize_v=True.')
    if quantize_v and q.dtype != torch.bfloat16:
        raise ValueError("quantize_v=True requires bfloat16 inputs.")
    topk_, cdf_ = _select(topk, cdfthreshd)
    out, sparsity = ops.sparge_sage_fwd(
        _to_nhd(q, tensor_layout),
        _to_nhd(k, tensor_layout),
        _to_nhd(v, tensor_layout),
        None,
        0.0 if scale is None else float(scale),
        bool(is_causal),
        topk_,
        cdf_,
        float(simthreshd1),
        float(pvthreshd),
        bool(attention_sink),
        bool(smooth_k),
        qk_dtype == "fp8",
        bool(quantize_v),
        int(q_block_tokens),
        bool(return_sparsity),
    )
    return _finish(out, sparsity, tensor_layout, return_sparsity)


def _scalar(value, name: str) -> float:
    if isinstance(value, Tensor):
        if value.numel() != 1:
            raise ValueError(f"Per-head {name} is not supported; pass a scalar.")
        return float(value.item())
    return float(value)


def _spas_sage2(q, k, v, *, topk, cdfthreshd, simthreshd1, pvthreshd, **kwargs):
    # Upstream accepts fp32/fp16/bf16 and quantizes internally. The CK kernel
    # quantizes from bf16, so other dtypes are converted and the output is
    # returned in the caller's dtype.
    dtype = q.dtype
    if dtype != torch.bfloat16:
        q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))
    result = sparge_sage_attn(
        q,
        k,
        v,
        topk=None if topk is None else _scalar(topk, "topk"),
        cdfthreshd=None if cdfthreshd is None else _scalar(cdfthreshd, "cdfthreshd"),
        simthreshd1=_scalar(simthreshd1, "simthreshd1"),
        pvthreshd=_scalar(pvthreshd, "pvthreshd"),
        **kwargs,
    )
    if dtype == torch.bfloat16:
        return result
    if isinstance(result, tuple):
        return result[0].to(dtype), result[1]
    return result.to(dtype)


def spas_sage2_attn_meansim_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    smooth_k: bool = True,
    simthreshd1=0.6,
    cdfthreshd=0.98,
    pvthreshd=50,
    attention_sink: bool = False,
    tensor_layout: str = "HND",
    output_dtype=torch.float16,
    return_sparsity: bool = False,
) -> Union[Tensor, Tuple[Tensor, float]]:
    """Drop-in for ``spas_sage_attn.spas_sage2_attn_meansim_cuda`` (CDF selection).

    Signature and defaults follow upstream SpargeAttn. ``output_dtype`` is
    accepted for compatibility and, as upstream, has no effect.
    """
    del output_dtype
    return _spas_sage2(
        q,
        k,
        v,
        topk=None,
        cdfthreshd=cdfthreshd,
        simthreshd1=simthreshd1,
        pvthreshd=pvthreshd,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        smooth_k=smooth_k,
        attention_sink=attention_sink,
        tensor_layout=tensor_layout,
        return_sparsity=return_sparsity,
    )


def spas_sage2_attn_meansim_topk_cuda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    smooth_k: bool = True,
    simthreshd1=-0.1,
    cdfthreshd=None,
    topk=0.5,
    pvthreshd=50,
    attention_sink: bool = False,
    tensor_layout: str = "HND",
    output_dtype=torch.float16,
    return_sparsity: bool = False,
) -> Union[Tensor, Tuple[Tensor, float]]:
    """Drop-in for ``spas_sage_attn.spas_sage2_attn_meansim_topk_cuda`` (top-k selection).

    Signature and defaults follow upstream SpargeAttn, which recommends this
    entry point. ``output_dtype`` is accepted for compatibility and, as
    upstream, has no effect.
    """
    del output_dtype
    return _spas_sage2(
        q,
        k,
        v,
        topk=topk,
        cdfthreshd=cdfthreshd,
        simthreshd1=simthreshd1,
        pvthreshd=pvthreshd,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        smooth_k=smooth_k,
        attention_sink=attention_sink,
        tensor_layout=tensor_layout,
        return_sparsity=return_sparsity,
    )
