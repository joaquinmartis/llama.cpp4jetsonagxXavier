#pragma once

#include "common-context.cuh"

// MUL_MAT_ID with MXFP4 weights for many tokens on sm_72 with FP16 tensor cores (WMMA m8n32k16, FP32 sums).
// src1 is converted to FP16 and not to INT8, so the results differ from those of MMQ. Off by default, see GGML_CUDA_VOLTA_MMQ_FP16.
bool ggml_cuda_should_use_mmq_fp16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// src1 is relu(tanh(x*scale)*softcap)^2, computed from x in the pass that converts it to FP16
struct ggml_cuda_mmq_fp16_act {
    float scale;
    float softcap;
};

// act: (optional) then src1 is the x of the activation
void ggml_cuda_mul_mat_id_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mmq_fp16_act * act = nullptr);

// MUL_MAT with Q8_0 weights for many tokens on sm_72, with the same tensor cores and without a copy of the weights in FP16.
// It replaces cuBLAS for these weights. Off by default, see GGML_CUDA_VOLTA_Q8_0_FP16.
bool ggml_cuda_should_use_mmq_fp16_dense(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_fp16_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
