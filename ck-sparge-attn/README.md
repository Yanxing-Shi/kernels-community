---
license: mit
tags:
- kernels
---
# ck-sparge-attn

Training-free block-sparse attention ([SpargeAttn](https://github.com/thu-ml/SpargeAttn),
ICML 2025) for AMD ROCm GPUs, built ahead of time from the
[Composable Kernel](https://github.com/ROCm/rocm-libraries/tree/develop/projects/composablekernel)
`ck_tile` SpargeAttention kernels and exposed as a Hugging Face Hub kernel.

The kernel predicts, per block of query tokens, which blocks of key tokens matter
(pooled block means, optional self-similarity gate, top-k or CDF selection) and
then runs attention over the selected blocks only. Everything runs on the GPU in
one call: there is no mask to build or pass in.

Composable Kernel sources: branch `users/yanxishi/ck/add_ck_sparge_attn`
([ROCm/rocm-libraries#9187](https://github.com/ROCm/rocm-libraries/pull/9187)),
vendored under `ck/` (MIT, © Advanced Micro Devices, Inc.).

## Functions

All functions take `q`, `k`, `v` as `(batch, heads, seqlen, headdim)` by default
(`tensor_layout="HND"`), or `(batch, seqlen, heads, headdim)` with
`tensor_layout="NHD"`, and return the output in the same layout and dtype as `q`.

### `sparge_attn(q, k, v, ...)`

Block-sparse attention on the unquantized inputs (`bfloat16` or `float16`).
This is the recommended entry point: it has no quantization error, so the only
approximation is the block selection.

### `sparge_sage_attn(q, k, v, ..., qk_dtype="int8", q_block_tokens=128, k_block_tokens=64, quantize_v=True)`

The same block selection with SageAttention-style quantization: INT8 (default)
or FP8 `q`/`k`.

| argument | default | meaning |
|---|---|---|
| `qk_dtype` | `"int8"` | `"int8"` or `"fp8"` quantization of `q` and `k`; `"fp8"` needs `quantize_v=True` |
| `q_block_tokens` | `128` | query block of the predicted mask, `128` or `256`; `256` needs `simthreshd1 <= 0` |
| `k_block_tokens` | `64` | key block of the predicted mask |
| `quantize_v` | `True` | quantize `v` to per-channel FP8 (`bfloat16` inputs); `False` keeps `v` in the input dtype, `bfloat16` or `float16` |
| `smooth_k` | `True` | subtract the per-channel mean of `k` before quantizing it |

### `spas_sage2_attn_meansim_topk_cuda(q, k, v, ...)` and `spas_sage2_attn_meansim_cuda(q, k, v, ...)`

Drop-in replacements for the upstream SpargeAttn entry points of the same name,
with the same arguments and defaults. They accept `float32`, `float16` and
`bfloat16` inputs and run `sparge_sage_attn` underneath.

### Selection arguments

| argument | default | meaning |
|---|---|---|
| `topk` | `0.5` | fraction of key blocks kept per query block (at least one) |
| `cdfthreshd` | `None` | keep the highest-scoring blocks until their cumulative probability reaches this value; set `topk=None` to use it |
| `simthreshd1` | `-0.1` | query blocks whose tokens are less self-similar than this attend to every key block; a value `<= 0` disables the gate |
| `pvthreshd` | `50.0` | during attention, skip a group of keys in a selected block when, for every query row of the group, the largest logit is this far below the row's running maximum; `0` disables it and selects a slightly faster kernel |
| `attention_sink` | `False` | always keep the first key block |
| `return_sparsity` | `False` | also return the fraction of key blocks that were dropped |

`is_causal` is supported. `attn_mask` and dropout are not.

## Supported configuration

This kernel is **precompiled**, so the supported configuration is fixed at
build time:

- architecture: gfx950 (MI355X)
- head dim: 128
- dtype: `bfloat16` and `float16`; `sparge_sage_attn` with `quantize_v=True` is `bfloat16` only
- block size, `sparge_attn`: 128 tokens for queries and keys, up to 131072 key tokens
- block size, `sparge_sage_attn`: 128 or 256 query tokens, 64 key tokens, up to 65536 key tokens
- forward only

## Quickstart

```python
import torch
from kernels import get_kernel

sparge = get_kernel("kernels-community/ck-sparge-attn", version=1)

q = torch.randn(2, 8, 16384, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 8, 16384, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(2, 8, 16384, 128, device="cuda", dtype=torch.bfloat16)

out = sparge.sparge_attn(q, k, v, topk=0.5)
out, sparsity = sparge.sparge_attn(q, k, v, topk=0.25, return_sparsity=True)
```

## Performance

MI355X, `bfloat16`, head dim 128, milliseconds per call, `pvthreshd=0`.
`F.scaled_dot_product_attention` is the dense baseline.

| batch × heads × seqlen | SDPA (dense) | `topk=1.0` | `topk=0.5` | `topk=0.25` |
|---|---|---|---|---|
| 2 × 8 × 16384 | 2.15 | 2.50 | 1.31 | 0.71 |
| 1 × 16 × 32768 | 8.58 | 9.85 | 5.00 | 2.62 |
| 1 × 24 × 4096 | 0.29 | 0.28 | 0.16 | 0.11 |

`topk=1.0` keeps every block, so it shows the overhead of the block-sparse
pipeline itself; the kernel is faster than dense attention once roughly a
sixth of the blocks are dropped.

`sparge_attn` runs on Composable Kernel's direct-to-LDS (`qr_async_trload`)
pipeline; `sparge_sage_attn` uses the `qr_async` pipeline.

## Updating the vendored sources

`ck/`, `instances/` and `build.toml` are generated. To pick up a newer
Composable Kernel:

```bash
python3 scripts/sync_ck.py --ck <rocm-libraries>/projects/composablekernel
```
