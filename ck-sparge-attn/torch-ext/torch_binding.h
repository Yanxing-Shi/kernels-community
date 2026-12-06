#pragma once

#include <torch/torch.h>

#include <optional>
#include <vector>

// Torch-library wrappers around the ck_tile SpargeAttention entry points in
// `sparge/sparge_torch.hip`. Scalars are double/int64_t as required for boxed ops.
// Q/K/V/out are [batch, seqlen, nheads, 128]; both ops return {out, sparsity}.

std::vector<at::Tensor> sparge_fwd(const at::Tensor& q,
                                   const at::Tensor& k,
                                   const at::Tensor& v,
                                   std::optional<at::Tensor> out,
                                   double softmax_scale,
                                   bool is_causal,
                                   double topk,
                                   double cdfthreshd,
                                   double simthreshd,
                                   double pvthreshd,
                                   bool attention_sink,
                                   bool return_sparsity);

std::vector<at::Tensor> sparge_sage_fwd(const at::Tensor& q,
                                        const at::Tensor& k,
                                        const at::Tensor& v,
                                        std::optional<at::Tensor> out,
                                        double softmax_scale,
                                        bool is_causal,
                                        double topk,
                                        double cdfthreshd,
                                        double simthreshd,
                                        double pvthreshd,
                                        bool attention_sink,
                                        bool smooth_k,
                                        bool qk_fp8,
                                        bool quantize_v,
                                        int64_t q_block_tokens,
                                        bool return_sparsity);
