#pragma once

#include "common-context.cuh"

// matmul with a tiny inner dimension, e.g. the hyper-connection stream mixing of NemoChonk (K = 3)
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// GGML_OP_HC_STEP: the hyper-connections of NemoChonk, the same bits as mul_mat_small_k and ADD
bool ggml_cuda_supports_hc_step(const ggml_tensor * op);
void ggml_cuda_op_hc_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
