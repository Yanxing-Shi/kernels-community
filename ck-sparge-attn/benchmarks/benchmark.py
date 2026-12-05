import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark

BLOCK = 128


def _pool(x):
    """Per-block mean of ``[B, H, S, D]`` (``S`` a multiple of ``BLOCK``)."""
    b, h, s, d = x.shape
    return x.float().view(b, h, s // BLOCK, BLOCK, d).mean(3)


def _reference(q, k, v, topk):
    """SpargeAttn top-k block selection followed by exact masked attention. Inputs are BSHD."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    mask = None
    if topk < 1.0:
        scores = (_pool(q) @ _pool(k).transpose(-1, -2)) * q.shape[-1] ** -0.5
        keep = max(1, int(topk * scores.shape[-1]))
        blocks = torch.zeros_like(scores, dtype=torch.bool)
        blocks.scatter_(-1, scores.topk(keep, dim=-1).indices, True)
        mask = blocks.repeat_interleave(BLOCK, -2).repeat_interleave(BLOCK, -1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)


class CKSpargeAttnBenchmark(Benchmark):
    seed: int = 42

    def _qkv(self, B, S, H, D=128):
        shape = (B, S, H, D)
        self.q = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
        self.k = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
        self.v = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
        self.out = torch.empty_like(self.q)

    def _run(self, topk):
        self.out = self.kernel.sparge_attn(
            self.q, self.k, self.v, topk=topk, pvthreshd=0.0, tensor_layout="NHD"
        )

    # Video-diffusion sized self-attention: 16k tokens, half of the key blocks kept.
    def setup_base(self):
        self._qkv(2, 16384, 8)

    def benchmark_base(self):
        self._run(0.5)

    def verify_base(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, 0.5)

    # Same shape with a quarter of the key blocks kept.
    def setup_sparse(self):
        self._qkv(2, 16384, 8)

    def benchmark_sparse(self):
        self._run(0.25)

    def verify_sparse(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, 0.25)

    # Every block kept: the cost of the block-sparse pipeline with nothing to skip.
    def setup_dense(self):
        self._qkv(2, 16384, 8)

    def benchmark_dense(self):
        self._run(1.0)

    def verify_dense(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, 1.0)

    def setup_large(self):
        self._qkv(1, 32768, 16)

    def benchmark_large(self):
        self._run(0.5)

    def verify_large(self) -> torch.Tensor:
        return _reference(self.q, self.k, self.v, 0.5)
