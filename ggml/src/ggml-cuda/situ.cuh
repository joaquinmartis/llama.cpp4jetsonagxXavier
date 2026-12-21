#pragma once

#include "common.cuh"

// Fused SiTU gate over the two halves g, u of a gate_up product.
//   a = sa1*tanh(sa0*g + ba0) + ba1
//   b = sb1*tanh(sb0*u + bb0) + bb1
//   y = (sigmoid(g)*a)*b
// scales: {sa0, ba0, sa1, ba1, sb0, bb0, sb1, bb1}
// g and u: rows of n elements, row stride s (elements).
void ggml_cuda_op_situ_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * g, const ggml_tensor * u,
        const float * scales, ggml_tensor * dst);
