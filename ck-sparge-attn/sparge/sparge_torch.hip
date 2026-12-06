// SPDX-License-Identifier: MIT
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

#include <torch/all.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>

#include "sparge_torch.h"
#include "sparse_attn_fwd.hpp"

#include "ck_tile/core.hpp"
#include "ck_tile/host/stream_config.hpp"

#include <cmath>
#include <string>

namespace ck_sparge {

// SageAttention V prequant in one pass: out = fp8(clamp(v / descale)), eight channels per thread.
// v is [batch, seqlen, nhead, 128] with arbitrary outer strides, out is the same shape, dense.
__global__ void quant_v_fp8_kernel(const ck_tile::bf16_t* v,
                                   long stride_b,
                                   long stride_s,
                                   long stride_h,
                                   const float* descale, // [batch, nhead, 128]
                                   ck_tile::fp8_t* out,
                                   int seqlen,
                                   int nhead,
                                   long num_groups,
                                   float fp8_max)
{
    const long gid = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(gid >= num_groups)
        return;
    const long row = gid >> 4;
    const int c0   = static_cast<int>(gid & 15) * 8;
    const long h   = row % nhead;
    const long t   = row / nhead;
    const long s   = t % seqlen;
    const long b   = t / seqlen;
    const ck_tile::bf16_t* src = v + b * stride_b + s * stride_s + h * stride_h + c0;
    const float* dsc           = descale + (b * nhead + h) * 128 + c0;
    ck_tile::fp8_t* dst        = out + row * 128 + c0;
    for(int i = 0; i < 8; ++i)
    {
        // Clamp before the cast: rounding can push the absmax element just past fp8_max.
        float x = ck_tile::type_convert<float>(src[i]) / dsc[i];
        x       = x > fp8_max ? fp8_max : (x < -fp8_max ? -fp8_max : x);
        dst[i]  = ck_tile::type_convert<ck_tile::fp8_t>(x);
    }
}

namespace {

constexpr int kHeadDim    = 128;
constexpr int kBlockSize  = 128;  // sparge Q / K routing block
constexpr int kMaxKBlocks = 1024; // mask-prediction sort capacity emitted by codegen

struct Shape
{
    int batch, seqlen_q, seqlen_k, nhead_q, nhead_k;
};

Shape check_common(const char* tag,
                   const at::Tensor& q,
                   const at::Tensor& k,
                   const at::Tensor& v,
                   bool is_causal,
                   float topk,
                   float cdfthreshd,
                   int k_block_size)
{
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), tag, ": q/k/v must be on a ROCm device");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                tag,
                ": q/k/v must be on the same device");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                tag,
                ": q/k/v must be [batch, seqlen, nheads, headdim]");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), tag, ": q/k/v dtypes must match");
    TORCH_CHECK(q.size(3) == kHeadDim && k.size(3) == kHeadDim && v.size(3) == kHeadDim,
                tag,
                ": only headdim=128 is compiled, got q/k/v headdim ",
                q.size(3),
                "/",
                k.size(3),
                "/",
                v.size(3));
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                tag,
                ": the headdim dimension of q/k/v must be dense (stride 1)");
    TORCH_CHECK(q.size(0) == k.size(0) && k.size(0) == v.size(0), tag, ": batch sizes must match");
    TORCH_CHECK(k.size(1) == v.size(1) && k.size(2) == v.size(2), tag, ": k/v shapes must match");
    TORCH_CHECK(k.size(2) > 0 && q.size(2) % k.size(2) == 0,
                tag,
                ": query heads must be a multiple of key/value heads");
    TORCH_CHECK(q.numel() > 0 && k.numel() > 0, tag, ": q/k/v must be non-empty");
    TORCH_CHECK(!is_causal || q.size(1) == k.size(1),
                tag,
                ": causal attention requires seqlen_q == seqlen_k");
    TORCH_CHECK((topk > 0.0f) != (cdfthreshd > 0.0f),
                tag,
                ": exactly one of topk / cdfthreshd must be > 0");
    TORCH_CHECK(topk <= 1.0f && cdfthreshd <= 1.0f, tag, ": topk / cdfthreshd must be <= 1");
    const int64_t num_k_blocks = (k.size(1) + k_block_size - 1) / k_block_size;
    TORCH_CHECK(num_k_blocks <= kMaxKBlocks,
                tag,
                ": seqlen_k=",
                k.size(1),
                " exceeds the supported maximum of ",
                kMaxKBlocks * k_block_size,
                " tokens");
    return Shape{static_cast<int>(q.size(0)),
                 static_cast<int>(q.size(1)),
                 static_cast<int>(k.size(1)),
                 static_cast<int>(q.size(2)),
                 static_cast<int>(k.size(2))};
}

at::Tensor make_out(const char* tag, const at::Tensor& q, std::optional<at::Tensor>& out_)
{
    if(out_.has_value())
    {
        at::Tensor out = out_.value();
        TORCH_CHECK(out.dtype() == q.dtype() && out.device() == q.device(),
                    tag,
                    ": out must match q's dtype and device");
        TORCH_CHECK(out.sizes() == q.sizes(), tag, ": out must have q's shape");
        TORCH_CHECK(out.stride(3) == 1, tag, ": the headdim dimension of out must be dense");
        return out;
    }
    return at::empty(q.sizes(), q.options());
}

// Fill the fields shared by fmha_sparge_fwd_args and fmha_sparge_sage_fwd_args.
template <typename Args>
void fill_common(Args& a,
                 const Shape& s,
                 const at::Tensor& q,
                 const at::Tensor& k,
                 const at::Tensor& v,
                 const at::Tensor& out,
                 float scale,
                 const mask_info& mask,
                 bool is_causal,
                 bool attention_sink)
{
    a.q_ptr = q.data_ptr();
    a.k_ptr = k.data_ptr();
    a.v_ptr = v.data_ptr();
    a.o_ptr = out.data_ptr();

    a.batch        = s.batch;
    a.seqlen_q     = s.seqlen_q;
    a.seqlen_k     = s.seqlen_k;
    a.max_seqlen_q = s.seqlen_q;
    a.hdim_q       = kHeadDim;
    a.hdim_v       = kHeadDim;
    a.nhead_q      = s.nhead_q;
    a.nhead_k      = s.nhead_k;
    a.scale_s      = scale;

    a.stride_q       = q.stride(1);
    a.stride_k       = k.stride(1);
    a.stride_v       = v.stride(1);
    a.stride_o       = out.stride(1);
    a.nhead_stride_q = q.stride(2);
    a.nhead_stride_k = k.stride(2);
    a.nhead_stride_v = v.stride(2);
    a.nhead_stride_o = out.stride(2);
    a.batch_stride_q = q.stride(0);
    a.batch_stride_k = k.stride(0);
    a.batch_stride_v = v.stride(0);
    a.batch_stride_o = out.stride(0);

    a.window_size_left  = mask.left;
    a.window_size_right = mask.right;
    a.mask_type         = static_cast<ck_tile::index_t>(mask.type);
    a.causal_type       = is_causal ? 1 : 0; // top-left
    a.attention_sink    = attention_sink;
}

sparge_hyperparam_args make_hp(float topk,
                               float cdfthreshd,
                               float simthreshd,
                               float pvthreshd,
                               bool smooth_k)
{
    sparge_hyperparam_args hp;
    hp.topk         = topk > 0.0f ? topk : 0.0f;
    hp.cdfthreshd   = cdfthreshd > 0.0f ? cdfthreshd : 0.0f;
    hp.simthreshold = simthreshd > 0.0f ? simthreshd : 0.0f; // <= 0 disables the sim gate
    hp.pvthreshd    = pvthreshd > 0.0f ? pvthreshd : 0.0f;   // 0 disables the P*V skip
    hp.smooth_k     = smooth_k;
    return hp;
}

// Realised K-block skip ratio, read from the valid-block counts ([b, hq, q_blocks] int32) the
// mask prediction wrote into the workspace. Reading it back synchronises with the device.
at::Tensor sparsity_tensor(bool requested,
                           const Shape& s,
                           const at::Tensor& workspace,
                           std::size_t vbn_off,
                           int q_block_size,
                           int k_block_size)
{
    float sparsity = -1.0f;
    if(requested)
    {
        const int64_t nq     = (s.seqlen_q + q_block_size - 1) / q_block_size;
        const int64_t nk     = (s.seqlen_k + k_block_size - 1) / k_block_size;
        const at::Tensor vbn = at::from_blob(
            static_cast<char*>(workspace.data_ptr()) + vbn_off,
            {s.batch, s.nhead_q, nq},
            at::TensorOptions().dtype(at::kInt).device(workspace.device()));
        const double valid = vbn.sum().item<double>();
        sparsity = static_cast<float>(1.0 - valid / double(s.batch * s.nhead_q * nq * nk));
    }
    return at::scalar_tensor(sparsity, at::TensorOptions().dtype(at::kFloat));
}

} // namespace

std::vector<at::Tensor> sparge_fwd(const at::Tensor& q,
                                   const at::Tensor& k,
                                   const at::Tensor& v,
                                   std::optional<at::Tensor> out_,
                                   float softmax_scale,
                                   bool is_causal,
                                   float topk,
                                   float cdfthreshd,
                                   float simthreshd,
                                   float pvthreshd,
                                   bool attention_sink,
                                   bool return_sparsity)
{
    const char* tag = "sparge_attn";
    const Shape s   = check_common(tag, q, k, v, is_causal, topk, cdfthreshd, kBlockSize);
    TORCH_CHECK(q.dtype() == at::kHalf || q.dtype() == at::kBFloat16,
                tag,
                ": q/k/v must be float16 or bfloat16");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard{q.device()};
    const hipStream_t stream = at::hip::getCurrentHIPStream();
    at::Tensor out           = make_out(tag, q, out_);

    const mask_info mask = mask_info::decode(is_causal ? "t" : "0", s.seqlen_q, s.seqlen_k);
    const float scale    = softmax_scale > 0.0f ? softmax_scale : 1.0f / std::sqrt(float(kHeadDim));

    fmha_sparge_fwd_traits traits;
    traits.hdim_q              = kHeadDim;
    traits.hdim_v              = kHeadDim;
    traits.data_type           = q.dtype() == at::kBFloat16 ? "bf16" : "fp16";
    traits.is_v_rowmajor       = true;
    traits.mask_type           = mask.type;
    traits.is_group_mode       = false;
    traits.bias_type           = 0;
    traits.has_logits_soft_cap = false;

    fmha_sparge_fwd_args args;
    fill_common(args, s, q, k, v, out, scale, mask, is_causal, attention_sink);
    args.pp_block_size = kBlockSize;
    args.hp = make_hp(topk, cdfthreshd, simthreshd, pvthreshd, /*smooth_k=*/false);

    const auto ws        = compute_sparge_workspace_layout(args);
    at::Tensor workspace = at::empty({static_cast<int64_t>(ws.total_bytes)},
                                     at::TensorOptions().dtype(at::kByte).device(q.device()));
    args.workspace_ptr   = workspace.data_ptr();

    const float ret = fmha_sparge_fwd(traits, args, ck_tile::stream_config{stream});
    TORCH_CHECK(ret >= 0.0f,
                tag,
                ": no compiled kernel instance for dtype=",
                traits.data_type,
                " causal=",
                is_causal);
    return {out, sparsity_tensor(return_sparsity, s, workspace, ws.vbn_off, kBlockSize, kBlockSize)};
}

std::vector<at::Tensor> sparge_sage_fwd(const at::Tensor& q,
                                        const at::Tensor& k,
                                        const at::Tensor& v,
                                        std::optional<at::Tensor> out_,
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
                                        bool return_sparsity)
{
    const char* tag = "sparge_sage_attn";
    const Shape s =
        check_common(tag, q, k, v, is_causal, topk, cdfthreshd, kSpargeSageKBlockSize);
    const bool is_bf16 = q.dtype() == at::kBFloat16;
    TORCH_CHECK(is_bf16 || q.dtype() == at::kHalf, tag, ": q/k/v must be float16 or bfloat16");
    TORCH_CHECK(is_bf16 || !quantize_v, tag, ": FP8 V (quantize_v) requires bfloat16 inputs");
    TORCH_CHECK(quantize_v || !qk_fp8, tag, ": FP8 Q/K (qk_fp8) requires quantize_v");
    TORCH_CHECK(q_block_tokens == kSpargeSageQTileSize ||
                    q_block_tokens == 2 * kSpargeSageQTileSize,
                tag,
                ": q_block_tokens must be 128 or 256, got ",
                q_block_tokens);
    TORCH_CHECK(q_block_tokens == kSpargeSageQTileSize || simthreshd <= 0.0f,
                tag,
                ": q_block_tokens=256 requires the similarity gate off (simthreshd <= 0)");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard{q.device()};
    const hipStream_t stream = at::hip::getCurrentHIPStream();
    at::Tensor out           = make_out(tag, q, out_);

    const mask_info mask = mask_info::decode(is_causal ? "t" : "0", s.seqlen_q, s.seqlen_k);
    const float scale    = softmax_scale > 0.0f ? softmax_scale : 1.0f / std::sqrt(float(kHeadDim));

    // SageAttention-style V prequant: per-(batch, kv_head, channel) absmax / fp8_max descale,
    // then FP8. The FP8 flavour must match the one ck_tile was compiled with.
#if CK_TILE_USE_OCP_FP8
    const auto fp8_dtype = at::ScalarType::Float8_e4m3fn;
#else
    const auto fp8_dtype = at::ScalarType::Float8_e4m3fnuz;
#endif
    at::Tensor v_dev = v;
    at::Tensor v_descale;
    if(quantize_v)
    {
        const float fp8_max =
            ck_tile::type_convert<float>(ck_tile::numeric<ck_tile::fp8_t>::max());
        const at::Tensor v_amax = v.abs().amax({1}).to(at::kFloat); // [b, hk, dv], exact in bf16
        v_descale               = at::where(v_amax > 0, v_amax / fp8_max, at::ones_like(v_amax))
                                         .contiguous();
        v_dev = at::empty(v.sizes(), v.options().dtype(fp8_dtype));
        {
            const long num_groups = static_cast<long>(v.numel() / 8);
            const unsigned block  = 256;
            hipLaunchKernelGGL(quant_v_fp8_kernel,
                               dim3(static_cast<unsigned>((num_groups + block - 1) / block)),
                               dim3(block),
                               0,
                               stream,
                               reinterpret_cast<const ck_tile::bf16_t*>(v.data_ptr()),
                               static_cast<long>(v.stride(0)),
                               static_cast<long>(v.stride(1)),
                               static_cast<long>(v.stride(2)),
                               reinterpret_cast<const float*>(v_descale.data_ptr()),
                               reinterpret_cast<ck_tile::fp8_t*>(v_dev.data_ptr()),
                               s.seqlen_k,
                               s.nhead_k,
                               num_groups,
                               fp8_max);
        }
    }

    // smooth_k: per-(batch, kv_head, channel) K mean, subtracted from K before quantization.
    at::Tensor km;
    if(smooth_k)
        km = k.mean(at::IntArrayRef{1}, false, at::kFloat).contiguous(); // [b, hk, d]

    fmha_sparge_sage_fwd_traits traits;
    traits.hdim_q        = kHeadDim;
    traits.hdim_v        = kHeadDim;
    traits.data_type     = !quantize_v ? (is_bf16 ? "i8bf16" : "i8fp16")
                                       : (qk_fp8 ? "fp8bf16" : "i8fp8bf16");
    traits.qscale        = "perwarp";
    traits.is_group_mode = false;
    traits.has_mask      = is_causal;
    traits.bias_type     = 0;

    fmha_sparge_sage_fwd_args args;
    fill_common(args, s, q, k, v_dev, out, scale, mask, is_causal, attention_sink);
    args.q_block_size           = static_cast<ck_tile::index_t>(q_block_tokens);
    args.k_block_size           = kSpargeSageKBlockSize;
    args.v_descale_ptr          = quantize_v ? v_descale.data_ptr() : nullptr;
    args.nhead_stride_v_descale = kHeadDim;
    args.batch_stride_v_descale = s.nhead_k * kHeadDim;
    args.km_ptr                 = smooth_k ? km.data_ptr() : nullptr;
    args.hp = make_hp(topk, cdfthreshd, simthreshd, pvthreshd, smooth_k);

    const auto ws        = compute_sparge_sage_workspace_layout(args);
    at::Tensor workspace = at::empty({static_cast<int64_t>(ws.total_bytes)},
                                     at::TensorOptions().dtype(at::kByte).device(q.device()));
    args.workspace_ptr   = workspace.data_ptr();

    const float ret = fmha_sparge_sage_fwd(traits, args, ck_tile::stream_config{stream});
    TORCH_CHECK(ret >= 0.0f,
                tag,
                ": no compiled kernel instance for data_type=",
                traits.data_type,
                " causal=",
                is_causal);

    return {out,
            sparsity_tensor(return_sparsity,
                            s,
                            workspace,
                            ws.base.vbn_off,
                            static_cast<int>(q_block_tokens),
                            kSpargeSageKBlockSize)};
}

} // namespace ck_sparge
