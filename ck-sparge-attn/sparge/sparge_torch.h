// SPDX-License-Identifier: MIT
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
#pragma once

#include <torch/torch.h>

#include <optional>
#include <vector>

// Torch entry points for the Composable Kernel (ck_tile) SpargeAttention kernels.
//
// All tensors are indexed [batch, seqlen, nheads, headdim]. Q/K/V may be arbitrary strided
// views as long as the last (headdim) dimension is dense, so an "HND" tensor can be passed
// as `t.transpose(1, 2)` without a copy.
//
// Returns {out, sparsity}. `sparsity` is a 0-dim fp32 CPU tensor holding the realised
// K-block skip ratio when `return_sparsity` is set (this forces a device sync), else -1.
namespace ck_sparge {

std::vector<at::Tensor> sparge_fwd(const at::Tensor& q, // [b, sq, hq, 128] fp16/bf16
                                   const at::Tensor& k, // [b, sk, hk, 128]
                                   const at::Tensor& v, // [b, sk, hk, 128]
                                   std::optional<at::Tensor> out,
                                   float softmax_scale,
                                   bool is_causal,
                                   float topk,
                                   float cdfthreshd,
                                   float simthreshd,
                                   float pvthreshd,
                                   bool attention_sink,
                                   bool return_sparsity);

std::vector<at::Tensor> sparge_sage_fwd(const at::Tensor& q, // [b, sq, hq, 128] bf16/fp16
                                        const at::Tensor& k, // [b, sk, hk, 128]
                                        const at::Tensor& v, // [b, sk, hk, 128]
                                        std::optional<at::Tensor> out,
                                        float softmax_scale,
                                        bool is_causal,
                                        float topk,
                                        float cdfthreshd,
                                        float simthreshd,
                                        float pvthreshd,
                                        bool attention_sink,
                                        bool smooth_k,
                                        bool qk_fp8,
                                        bool quantize_v,
                                        int64_t q_block_tokens,
                                        bool return_sparsity);

} // namespace ck_sparge
