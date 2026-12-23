#include "mm-small-k.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cstdlib>

// one thread per column n of dst: dst[n, m] = sum_k x[m, k] * y[n, k]
template <typename T>
static __global__ void mul_mat_small_k(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int K, const int M, const int64_t N, const int64_t s01, const int64_t s11, const int64_t sd1) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    float yv[MM_SMALL_K_MAX_K];
#pragma unroll
    for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
        yv[k] = k < K ? y[n*s11 + k] : 0.0f;
    }

    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < MM_SMALL_K_MAX_K; ++k) {
            if (k < K) {
                acc += ggml_cuda_cast<float>(x[m*s01 + k]) * yv[k];
            }
        }
        dst[n*sd1 + m] = acc;
    }
}

template <typename T>
static void mul_mat_small_k_cuda(
        const T * x, const float * y, float * dst, const int K, const int M, const int64_t N,
        const int64_t s01, const int64_t s11, const int64_t sd1, cudaStream_t stream) {
    constexpr int block_size = 256;
    const dim3 grid((N + block_size - 1) / block_size);
    mul_mat_small_k<<<grid, block_size, 0, stream>>>(x, y, dst, K, M, N, s01, s11, sd1);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // for A/B runs with one binary, only the presence of the variable is checked
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MM_SMALL_K") != nullptr;
    if (disabled) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > MM_SMALL_K_MAX_K || src0->ne[1] > MM_SMALL_K_MAX_M) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    // elements along K must be contiguous, rows and columns may be strided
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % ggml_type_size(src0->type) != 0 || src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && src0->ne[0] == src1->ne[0]);

    const int     K = (int) src0->ne[0];
    const int     M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N == 0 || M == 0) {
        return;
    }

    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);

    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    switch (src0->type) {
        case GGML_TYPE_F32:
            mul_mat_small_k_cuda((const float *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_F16:
            mul_mat_small_k_cuda((const half *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        case GGML_TYPE_BF16:
            mul_mat_small_k_cuda((const nv_bfloat16 *) src0->data, y, d, K, M, N, s01, s11, sd1, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static constexpr int HC_STEP_STREAMS = 3;

// thread t computes the elements t, t + (number of threads), ...
template <typename T_mix, int n_read>
static __global__ void hc_step(
        const float * __restrict__ streams, const T_mix * __restrict__ mix, const float * __restrict__ write, const float * __restrict__ update,
        const float * __restrict__ read0, const float * __restrict__ read1, float * __restrict__ dst, const int64_t n) {
    constexpr int S = HC_STEP_STREAMS;

    float wm[S][S];
    float ww[S];
    float wr[2][S];
#pragma unroll
    for (int k = 0; k < S; ++k) {
#pragma unroll
        for (int m = 0; m < S; ++m) {
            wm[m][k] = ggml_cuda_cast<float>(mix[m*S + k]);
        }
        ww[k]    = write[k];
        wr[0][k] = n_read > 0 ? read0[k] : 0.0f;
        wr[1][k] = n_read > 1 ? read1[k] : 0.0f;
    }

    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        float x[S];
#pragma unroll
        for (int k = 0; k < S; ++k) {
            x[k] = streams[i*S + k];
        }
        const float u = update[i];

        float y[S];
#pragma unroll
        for (int m = 0; m < S; ++m) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < S; ++k) {
                acc += wm[m][k] * x[k];
            }
            // the product was rounded in its own tensor, so it must not be fused with the sum
            y[m] = __fadd_rn(acc, __fmul_rn(ww[m], u));
            dst[i*S + m] = y[m];
        }
#pragma unroll
        for (int r = 0; r < n_read; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < S; ++k) {
                acc += wr[r][k] * y[k];
            }
            dst[(S + r)*n + i] = acc;
        }
    }
}

bool ggml_cuda_supports_hc_step(const ggml_tensor * op) {
    return op->src[0]->ne[0] == HC_STEP_STREAMS;
}

template <typename T_mix>
static void hc_step_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n      = dst->src[0]->ne[1];
    const int     n_read = (dst->src[4] != nullptr) + (dst->src[5] != nullptr);

    constexpr int block_size = 256;
    // enough blocks to fill the GPU, the weights are read once per thread
    const int64_t max_blocks = 64*ggml_cuda_info().devices[ctx.device].nsm;
    const dim3 grid(std::min<int64_t>((n + block_size - 1)/block_size, max_blocks));

    const auto kernel = n_read == 0 ? hc_step<T_mix, 0> : n_read == 1 ? hc_step<T_mix, 1> : hc_step<T_mix, 2>;
    kernel<<<grid, block_size, 0, ctx.stream()>>>((const float *) dst->src[0]->data, (const T_mix *) dst->src[1]->data,
        (const float *) dst->src[2]->data, (const float *) dst->src[3]->data, n_read > 0 ? (const float *) dst->src[4]->data : nullptr,
        n_read > 1 ? (const float *) dst->src[5]->data : nullptr, (float *) dst->data, n);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hc_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->ne[1] == 0) {
        return;
    }
    if (dst->src[1]->type == GGML_TYPE_BF16) {
        hc_step_cuda<nv_bfloat16>(ctx, dst);
    } else {
        hc_step_cuda<float>(ctx, dst);
    }
}
