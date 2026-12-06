"""Numerical tests for the Composable Kernel SpargeAttention Hub kernel.

Run with `pytest tests/test_sparge_attn.py` on a ROCm host (gfx950).

The kernel is checked against an independent PyTorch implementation of the
SpargeAttn block selection (pooled Q/K block means -> softmax -> top-k / CDF),
followed by exact masked attention in fp32. Only head dim 128 is compiled, and
the quantized variant needs gfx950.
"""

import math

import kernels
import pytest
import torch

BLOCK = 128
SAGE_K_BLOCK = 64

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm device")


def _is_gfx950() -> bool:
    return torch.cuda.is_available() and "MI35" in torch.cuda.get_device_name(0)


needs_gfx950 = pytest.mark.skipif(not _is_gfx950(), reason="sparge_sage needs gfx950")


@pytest.fixture(scope="module")
def sparge():
    return kernels.get_kernel("kernels-community/ck-sparge-attn", version=1)


def _pool(x: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """Per-block mean of ``[B, H, S, D]`` -> ``[B, H, ceil(S / block), D]``."""
    b, h, s, d = x.shape
    nb = (s + block - 1) // block
    padded = torch.zeros(b, h, nb * block, d, dtype=torch.float32, device=x.device)
    padded[:, :, :s] = x.float()
    counts = torch.full((nb,), block, device=x.device, dtype=torch.float32)
    counts[-1] = s - (nb - 1) * block
    return padded.view(b, h, nb, block, d).sum(3) / counts.view(1, 1, nb, 1)


def _block_map(q, k, *, topk=None, cdfthreshd=None, causal=False, sink=False, q_block=BLOCK, k_block=BLOCK):
    """SpargeAttn block selection with the similarity gate disabled. ``q``/``k`` are BHSD."""
    scores = _pool(q, q_block) @ _pool(k, k_block).transpose(-1, -2) * q.shape[-1] ** -0.5
    nq, nk = scores.shape[-2:]
    if causal:
        last_q = (torch.arange(nq, device=q.device) + 1) * q_block - 1
        first_k = torch.arange(nk, device=q.device) * k_block
        allowed = first_k.unsqueeze(0) <= last_q.unsqueeze(1)
        scores = scores.masked_fill(~allowed, float("-inf"))
    probs = scores.softmax(-1)
    order = probs.sort(-1, descending=True)
    if topk is not None:
        count = torch.full(probs.shape[:-1], max(1, int(topk * nk)), device=q.device)
    else:
        cdf = order.values.cumsum(-1)
        thresh = torch.full((*probs.shape[:-1], 1), cdfthreshd, device=q.device)
        count = torch.searchsorted(cdf, thresh, right=True).squeeze(-1).clamp(min=1)
    rank = torch.arange(nk, device=q.device).expand_as(probs)
    keep_sorted = rank < count.unsqueeze(-1)
    keep = torch.zeros_like(keep_sorted).scatter(-1, order.indices, keep_sorted)
    if causal:
        keep &= allowed
    if sink:
        keep[..., 0] = True
    return keep


def _reference(q, k, v, *, block_map=None, mask=None, causal=False, q_block=BLOCK, k_block=BLOCK):
    """Exact fp32 attention over BSHD inputs, optionally restricted to a block map or to a
    per-element ``[b, h, sq, sk]`` mask."""
    b, sq, h, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    g = h // hk
    q_ = q.transpose(1, 2).float()
    k_ = k.transpose(1, 2).float().repeat_interleave(g, 1)
    v_ = v.transpose(1, 2).float().repeat_interleave(g, 1)
    attn = q_ @ k_.transpose(-1, -2) / math.sqrt(d)
    if block_map is not None:
        mask = block_map.repeat_interleave(q_block, -2).repeat_interleave(k_block, -1)[..., :sq, :sk]
    if mask is not None:
        attn = attn.masked_fill(~mask, float("-inf"))
    if causal:
        attn = attn.masked_fill(~torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(), float("-inf"))
    return (attn.softmax(-1) @ v_).transpose(1, 2)


def _qkv(b, sq, sk, h, hk, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, sq, h, 128, device="cuda", generator=g).to(dtype)
    k = torch.randn(b, sk, hk, 128, device="cuda", generator=g).to(dtype)
    v = torch.randn(b, sk, hk, 128, device="cuda", generator=g).to(dtype)
    return q, k, v


def _rel_l1(out, ref):
    return ((out.float() - ref).abs().sum() / ref.abs().sum()).item()


def _expected_map(q, k, **kw):
    g = q.shape[2] // k.shape[2]
    return _block_map(q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(g, 1), **kw)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
def test_dense_selection_matches_exact_attention(sparge, dtype, causal):
    sparge_attn = sparge.sparge_attn

    q, k, v = _qkv(2, 1024, 1024, 4, 4, dtype)
    out, sparsity = sparge_attn(
        q, k, v, topk=1.0, pvthreshd=0.0, is_causal=causal, tensor_layout="NHD", return_sparsity=True
    )
    ref = _reference(q, k, v, causal=causal)
    assert out.dtype == dtype and out.shape == q.shape
    if not causal:
        assert sparsity == pytest.approx(0.0, abs=1e-6)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "sq,sk,h,hk",
    [(2048, 2048, 4, 4), (2048, 2048, 8, 2), (1000, 1900, 4, 4), (1024, 4096, 2, 2)],
)
@pytest.mark.parametrize("topk", [0.25, 0.5])
def test_topk_matches_block_sparse_reference(sparge, sq, sk, h, hk, topk):
    sparge_attn = sparge.sparge_attn

    q, k, v = _qkv(2, sq, sk, h, hk, torch.bfloat16)
    out, sparsity = sparge_attn(
        q, k, v, topk=topk, pvthreshd=0.0, tensor_layout="NHD", return_sparsity=True
    )
    block_map = _expected_map(q, k, topk=topk)
    ref = _reference(q, k, v, block_map=block_map)
    assert sparsity == pytest.approx(1.0 - block_map.float().mean().item(), abs=1e-6)
    assert _rel_l1(out, ref) < 1e-2


def test_cdf_matches_block_sparse_reference(sparge):
    sparge_attn = sparge.sparge_attn

    # Scale Q up so the pooled block scores are peaked enough for the CDF to drop blocks.
    q, k, v = _qkv(1, 2048, 2048, 4, 4, torch.bfloat16)
    q = q * 4
    out, sparsity = sparge_attn(
        q, k, v, topk=None, cdfthreshd=0.9, pvthreshd=0.0, tensor_layout="NHD", return_sparsity=True
    )
    block_map = _expected_map(q, k, cdfthreshd=0.9)
    expected = 1.0 - block_map.float().mean().item()
    assert 0.05 < expected < 0.95
    # A block whose cumulative probability lands within rounding of the threshold may flip.
    assert sparsity == pytest.approx(expected, abs=0.02)
    assert _rel_l1(out, _reference(q, k, v, block_map=block_map)) < 5e-2


@pytest.mark.kernels_ci
def test_long_sequence_selection(sparge):
    """More than 64 key blocks: the block scores come from the separate score kernel, and the
    mask prediction sorts across wavefronts. The result must match the reference selection and
    be the same on every call."""
    sparge_attn = sparge.sparge_attn

    q, k, v = _qkv(1, 9000, 16384, 2, 2, torch.bfloat16)
    kw = dict(topk=0.25, pvthreshd=0.0, tensor_layout="NHD")
    out = sparge_attn(q, k, v, **kw)
    block_map = _expected_map(q, k, topk=0.25)
    assert _rel_l1(out, _reference(q, k, v, block_map=block_map)) < 1e-2
    for _ in range(3):
        assert torch.equal(out, sparge_attn(q, k, v, **kw))


@pytest.mark.kernels_ci
def test_causal_topk_and_sink(sparge):
    sparge_attn = sparge.sparge_attn

    q, k, v = _qkv(1, 2048, 2048, 4, 4, torch.bfloat16)
    out = sparge_attn(
        q, k, v, topk=0.5, pvthreshd=0.0, is_causal=True, attention_sink=True, tensor_layout="NHD"
    )
    block_map = _expected_map(q, k, topk=0.5, causal=True, sink=True)
    assert _rel_l1(out, _reference(q, k, v, block_map=block_map, causal=True)) < 1e-2


# The stage-2 (pvthreshd) filter works on 32 query rows (one wave) x 64 keys, the warp-level
# granularity of the upstream SpargeAttn kernels.
PV_ROWS, PV_KEYS = 32, 64


def _pv_skip_mask(q, k, pvthreshd):
    """Stage-2 filter on dense selection, as a ``[b, h, sq, sk]`` mask: key tiles are visited in
    order, and a tile is dropped for a group of query rows when every row's raw QK maximum inside
    it is more than ``pvthreshd`` below that row's running maximum. ``q``/``k`` are BSHD with
    equal head counts."""
    q_, k_ = q.transpose(1, 2).float(), k.transpose(1, 2).float()
    b, h, sq, _ = q_.shape
    nq, nk = sq // PV_ROWS, k_.shape[2] // PV_KEYS
    raw = (q_ @ k_.transpose(-1, -2)).view(b, h, nq, PV_ROWS, nk, PV_KEYS)
    local = raw.amax(-1)  # [b, h, nq, PV_ROWS, nk]
    running = local.cummax(-1).values
    keep = ((local - running) >= -pvthreshd).any(3)  # [b, h, nq, nk]
    return keep.repeat_interleave(PV_ROWS, -2).repeat_interleave(PV_KEYS, -1)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_pv_threshold_skips_low_contribution_blocks(sparge, dtype):
    sparge_attn = sparge.sparge_attn

    q, k, v = _qkv(2, 1024, 2048, 4, 4, dtype, seed=3)
    # Give the K blocks very different magnitudes so later, weaker blocks fall under the threshold.
    gains = torch.tensor([1.0, 0.1, 0.9, 0.05, 0.3, 1.2, 0.02, 0.5] * 2, device="cuda")
    k = (k.float() * gains.repeat_interleave(BLOCK).view(1, -1, 1, 1)).to(dtype)
    pvthreshd = 12.0
    keep = _pv_skip_mask(q, k, pvthreshd)
    skipped = 1.0 - keep.float().mean().item()
    assert 0.2 < skipped < 0.8

    out = sparge_attn(q, k, v, topk=1.0, pvthreshd=pvthreshd, tensor_layout="NHD")
    ref_skip = _reference(q, k, v, mask=keep)
    ref_dense = _reference(q, k, v)
    assert _rel_l1(ref_skip, ref_dense) > 5e-2  # the skip is observable in the output
    assert _rel_l1(out, ref_skip) < 1e-2

    dense = sparge_attn(q, k, v, topk=1.0, pvthreshd=0.0, tensor_layout="NHD")
    assert _rel_l1(dense, ref_dense) < 1e-2


def test_layouts_agree(sparge):
    sparge_attn = sparge.sparge_attn

    q, k, v = _qkv(2, 1024, 1024, 4, 4, torch.bfloat16)
    nhd = sparge_attn(q, k, v, topk=0.5, tensor_layout="NHD")
    hnd = sparge_attn(
        *(t.transpose(1, 2).contiguous() for t in (q, k, v)), topk=0.5, tensor_layout="HND"
    )
    torch.testing.assert_close(hnd.transpose(1, 2), nhd)


def test_similarity_gate_keeps_dissimilar_blocks_dense(sparge):
    sparge_attn = sparge.sparge_attn

    # Random blocks have ~0 self-similarity, so a positive threshold keeps every block.
    q, k, v = _qkv(1, 2048, 2048, 4, 4, torch.bfloat16)
    out, sparsity = sparge_attn(
        q, k, v, topk=0.25, simthreshd1=0.6, pvthreshd=0.0, tensor_layout="NHD", return_sparsity=True
    )
    assert sparsity == pytest.approx(0.0, abs=1e-6)
    torch.testing.assert_close(out.float(), _reference(q, k, v), atol=2e-2, rtol=2e-2)


@needs_gfx950
@pytest.mark.parametrize("qk_dtype", ["int8", "fp8"])
@pytest.mark.parametrize("causal", [False, True])
def test_sage_dense_selection_is_close_to_exact(sparge, qk_dtype, causal):
    sparge_sage_attn = sparge.sparge_sage_attn

    q, k, v = _qkv(2, 2048, 2048, 4, 4, torch.bfloat16)
    out = sparge_sage_attn(
        q, k, v, topk=1.0, pvthreshd=0.0, is_causal=causal, qk_dtype=qk_dtype, tensor_layout="NHD"
    )
    ref = _reference(q, k, v, causal=causal)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > (0.98 if qk_dtype == "int8" else 0.95)


@needs_gfx950
@pytest.mark.parametrize("qk_dtype", ["int8", "fp8"])
def test_sage_partial_last_block(sparge, qk_dtype):
    """A sequence that ends early in its last block: the unused quantization scale groups of
    one head must not spill into the next head's."""
    sparge_sage_attn = sparge.sparge_sage_attn

    q, k, v = _qkv(1, 4160, 4160, 2, 2, torch.bfloat16)
    kw = dict(topk=1.0, pvthreshd=0.0, is_causal=True, qk_dtype=qk_dtype, tensor_layout="NHD")
    out = sparge_sage_attn(q, k, v, **kw)
    ref = _reference(q, k, v, causal=True)
    assert (out.float() - ref).abs().max().item() < 0.5
    assert torch.equal(out, sparge_sage_attn(q, k, v, **kw))


@pytest.mark.kernels_ci
@needs_gfx950
@pytest.mark.parametrize("qk_dtype", ["int8", "fp8"])
def test_sage_topk_matches_block_sparse_reference(sparge, qk_dtype):
    sparge_sage_attn = sparge.sparge_sage_attn

    q, k, v = _qkv(2, 2048, 2048, 8, 2, torch.bfloat16)
    out, sparsity = sparge_sage_attn(
        q, k, v, topk=0.5, pvthreshd=0.0, qk_dtype=qk_dtype, tensor_layout="NHD", return_sparsity=True
    )
    block_map = _expected_map(q, k, topk=0.5, k_block=SAGE_K_BLOCK)
    ref = _reference(q, k, v, block_map=block_map, k_block=SAGE_K_BLOCK)
    assert sparsity == pytest.approx(0.5, abs=1e-6)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > (0.98 if qk_dtype == "int8" else 0.95)


@pytest.mark.kernels_ci
@needs_gfx950
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("q_block", [128, 256])
@pytest.mark.parametrize("causal", [False, True])
def test_sage_unquantized_v_matches_block_sparse_reference(sparge, dtype, q_block, causal):
    sparge_sage_attn = sparge.sparge_sage_attn

    q, k, v = _qkv(2, 2000, 2000, 8, 2, dtype)
    out, sparsity = sparge_sage_attn(
        q,
        k,
        v,
        topk=0.5,
        simthreshd1=-1.0,
        pvthreshd=0.0,
        is_causal=causal,
        tensor_layout="NHD",
        q_block_tokens=q_block,
        quantize_v=False,
        return_sparsity=True,
    )
    assert out.dtype == dtype
    geometry = dict(q_block=q_block, k_block=SAGE_K_BLOCK)
    block_map = _expected_map(q, k, topk=0.5, causal=causal, **geometry)
    ref = _reference(q, k, v, block_map=block_map, causal=causal, **geometry)
    assert sparsity == pytest.approx(1.0 - block_map.float().mean().item(), abs=1e-6)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.99


@needs_gfx950
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_upstream_named_entry_points(sparge, dtype):
    sparge_sage_attn = sparge.sparge_sage_attn
    spas_sage2_attn_meansim_cuda = sparge.spas_sage2_attn_meansim_cuda
    spas_sage2_attn_meansim_topk_cuda = sparge.spas_sage2_attn_meansim_topk_cuda

    q, k, v = (t.transpose(1, 2).contiguous() for t in _qkv(1, 1024, 1024, 4, 4, torch.bfloat16))
    args = tuple(t.to(dtype) for t in (q, k, v))

    # Upstream defaults: HND layout, top-k 0.5 with the similarity gate off.
    out, sparsity = spas_sage2_attn_meansim_topk_cuda(*args, return_sparsity=True)
    assert out.dtype == dtype and out.shape == q.shape
    assert sparsity == pytest.approx(0.5, abs=1e-6)
    torch.testing.assert_close(out, sparge_sage_attn(q, k, v, topk=0.5).to(dtype))

    # Upstream CDF defaults keep the 0.6 similarity gate, which is dense on random blocks.
    out, sparsity = spas_sage2_attn_meansim_cuda(*args, return_sparsity=True)
    assert out.dtype == dtype and sparsity == pytest.approx(0.0, abs=1e-6)


@pytest.mark.kernels_ci
def test_rejects_unsupported_inputs(sparge):
    sparge_attn = sparge.sparge_attn
    sparge_sage_attn = sparge.sparge_sage_attn

    q, k, v = _qkv(1, 256, 256, 2, 2, torch.bfloat16)
    with pytest.raises(ValueError):
        sparge_attn(q, k, v, topk=0.5, cdfthreshd=0.9)
    with pytest.raises(ValueError):
        sparge_attn(q, k, v, topk=None)
    with pytest.raises(ValueError):
        sparge_attn(q, k, v, attn_mask=torch.ones(1))
    with pytest.raises(RuntimeError):
        sparge_attn(q[..., :64], k[..., :64], v[..., :64], tensor_layout="NHD")
    with pytest.raises(ValueError):
        sparge_sage_attn(q.half(), k.half(), v.half(), tensor_layout="NHD")
    with pytest.raises(ValueError):
        sparge_sage_attn(q, k, v, qk_dtype="fp8", quantize_v=False)
    with pytest.raises(ValueError):
        sparge_sage_attn(q, k, v, q_block_tokens=64)
    with pytest.raises(ValueError):
        sparge_sage_attn(q, k, v, k_block_tokens=128)
    with pytest.raises(ValueError):
        sparge_sage_attn(q, k, v, q_block_tokens=256, simthreshd1=0.6)
