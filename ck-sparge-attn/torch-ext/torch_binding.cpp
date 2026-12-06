#include <torch/library.h>

#include <optional>
#include <vector>

#include "registration.h"
#include "torch_binding.h"

// Forward declarations of the Composable-Kernel interfaces (defined in
// `sparge/sparge_torch.hip`). Declared here rather than by including the kernel-section
// header so this host translation unit does not depend on the ck_tile include directories.
namespace ck_sparge {
std::vector<at::Tensor> sparge_fwd(const at::Tensor& q,
                                   const at::Tensor& k,
                                   const at::Tensor& v,
                                   std::optional<at::Tensor> out,
                                   float softmax_scale,
                                   bool is_causal,
                                   float topk,
                                   float cdfthreshd,
                                   float simthreshd,
                                   float pvthreshd,
                                   bool attention_sink,
                                   bool return_sparsity);

std::vector<at::Tensor> sparge_sage_fwd(const at::Tensor& q,
                                        const at::Tensor& k,
                                        const at::Tensor& v,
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
                                   bool return_sparsity)
{
    return ck_sparge::sparge_fwd(q,
                                 k,
                                 v,
                                 out,
                                 static_cast<float>(softmax_scale),
                                 is_causal,
                                 static_cast<float>(topk),
                                 static_cast<float>(cdfthreshd),
                                 static_cast<float>(simthreshd),
                                 static_cast<float>(pvthreshd),
                                 attention_sink,
                                 return_sparsity);
}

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
                                        bool return_sparsity)
{
    return ck_sparge::sparge_sage_fwd(q,
                                      k,
                                      v,
                                      out,
                                      static_cast<float>(softmax_scale),
                                      is_causal,
                                      static_cast<float>(topk),
                                      static_cast<float>(cdfthreshd),
                                      static_cast<float>(simthreshd),
                                      static_cast<float>(pvthreshd),
                                      attention_sink,
                                      smooth_k,
                                      qk_fp8,
                                      quantize_v,
                                      q_block_tokens,
                                      return_sparsity);
}

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops)
{
    ops.def("sparge_fwd("
            "Tensor q, "
            "Tensor k, "
            "Tensor v, "
            "Tensor(out!)? out, "
            "float softmax_scale, "
            "bool is_causal, "
            "float topk, "
            "float cdfthreshd, "
            "float simthreshd, "
            "float pvthreshd, "
            "bool attention_sink, "
            "bool return_sparsity) -> Tensor[]");
    ops.impl("sparge_fwd", torch::kCUDA, &sparge_fwd);

    ops.def("sparge_sage_fwd("
            "Tensor q, "
            "Tensor k, "
            "Tensor v, "
            "Tensor(out!)? out, "
            "float softmax_scale, "
            "bool is_causal, "
            "float topk, "
            "float cdfthreshd, "
            "float simthreshd, "
            "float pvthreshd, "
            "bool attention_sink, "
            "bool smooth_k, "
            "bool qk_fp8, "
            "bool quantize_v, "
            "int q_block_tokens, "
            "bool return_sparsity) -> Tensor[]");
    ops.impl("sparge_sage_fwd", torch::kCUDA, &sparge_sage_fwd);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
