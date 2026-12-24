#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q5_P:    return vec_dot_qp_q8_1<block_q5_p>;
        case GGML_TYPE_Q6_P:    return vec_dot_qp_q8_1<block_q6_p>;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_P:    return VDR_QP_Q8_1_MMVQ;
        case GGML_TYPE_Q6_P:    return VDR_QP_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// Q5_P and Q6_P with one or two columns can use only the warps that have weights to read: with short rows (K = 768 to 4096) two or three of
// the four warps of a block have none, but they keep the block from being replaced. There is only one iteration, so the sums are the same.
// small_k: the first of these kernels, or the one with a warp for each row if there is one column. halve_iters: half of its warps
static constexpr __host__ __device__ bool mmvq_qp_warps(ggml_type type, int ncols_dst, int table_id) {
    return (type == GGML_TYPE_Q5_P || type == GGML_TYPE_Q6_P) && ncols_dst <= 2 &&
        (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_TURING);
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (small_k && mmvq_qp_warps(type, ncols_dst, table_id)) {
        return (ncols_dst == 1 ? 4 : 2) / (halve_iters ? 2 : 1);
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (small_k && mmvq_qp_warps(type, ncols_dst, table_id)) {
        return ncols_dst == 1 ? 4 : 2;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// prmt with 4 byte selectors of 4 bits in s: bits 0-2 select a byte of hi:lo, bit 3 repeats the sign bit of that byte
static __device__ __forceinline__ uint32_t mxfp4_prmt(const uint32_t lo, const uint32_t hi, const uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(s));
    return r;
}

// The 8 values of an MXFP4 word as magnitudes: p[i] has the positive ones and n[i] the negative ones, the others are 0.
// The magnitudes are not negative, so the byte for a selector with bit 3 is 0 and the 16 values need no second table.
// The order is that of the 4 bit values, see mxfp4_order.
struct mxfp4_magnitudes {
    int p[2];
    int n[2];
};

static __device__ __forceinline__ mxfp4_magnitudes mxfp4_split(const uint32_t q) {
    constexpr uint32_t lo = 0x03020100; // 2*{0, 0.5, 1, 1.5}
    constexpr uint32_t hi = 0x0C080604; // 2*{2, 3, 4, 6}
    const uint32_t inv = q ^ 0x88888888;
    return { { (int) mxfp4_prmt(lo, hi, q),   (int) mxfp4_prmt(lo, hi, q   >> 16) },
             { (int) mxfp4_prmt(lo, hi, inv), (int) mxfp4_prmt(lo, hi, inv >> 16) } };
}

// The low 4 bits of a byte of MXFP4 are value j, the high 4 bits are value j + 16: a = values j to j + 3, b = values j + 16 to j + 19
static __device__ __forceinline__ int2 mxfp4_order(const int a, const int b) {
    return make_int2(__byte_perm(a, b, 0x5140), __byte_perm(a, b, 0x7362));
}

// vec_dot_mxfp4_q8_1 with aligned loads of the weights. A block has 17 bytes, so its data has no alignment and
// vec_dot_mxfp4_q8_1 needs 9 loads of one byte per thread. The result is the same bit for bit.
// load == 0: byte loads, load == 1: 3 loads of 4 bytes and the exponent, load == 2: 2 loads of 16 bytes, which hold the whole block,
// load == 3: the loads of 1, and instead of the weights the q8_1 values are reordered, which the rows of a warp share.
// The result is d*sumi.
template <int load>
static __device__ __forceinline__ void vec_dot_mxfp4_q8_1_parts(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int kbx, const int iqs, float & d, int & sumi) {
    static_assert(VDR_MXFP4_Q8_1_MMVQ == 2, "bad vdr");
    const block_mxfp4 * bq4 = (const block_mxfp4 *) vbq + kbx;
    const int         * q8  = (const int *) bq8_1->qs + iqs;

    // every load has at least one byte of the block, so nothing is read outside of the allocation
    uint32_t q[2];
    uint32_t e;
    if constexpr (load == 0) {
        q[0] = get_int_b1(bq4->qs, iqs);
        q[1] = get_int_b1(bq4->qs, iqs + 1);
        e    = bq4->e;
    } else if constexpr (load == 1 || load == 3) {
        const uintptr_t  a  = (uintptr_t) bq4->qs + 4*iqs;
        const uint32_t * a0 = (const uint32_t *) (a & ~(uintptr_t) 3);
        const uint32_t * a2 = (const uint32_t *) ((a + 7) & ~(uintptr_t) 3); // a0 + 1 if a is aligned
        const uint32_t   sh = 8*(a & 3);
        const uint32_t   w1 = a0[1];
        q[0] = __funnelshift_r(a0[0], w1,  sh);
        q[1] = __funnelshift_r(w1,    *a2, sh);
        e    = bq4->e;
    } else {
        const uintptr_t a  = (uintptr_t) bq4;
        const uint4   * a0 = (const uint4 *) (a & ~(uintptr_t) 15);
        const uint4     lo = a0[0];
        const uint4     hi = a0[1];

        const auto word = [&](const uint32_t i) { // word i of lo and hi, without an array in local memory
            const uint32_t v0 = i & 1 ? lo.y : lo.x;
            const uint32_t v1 = i & 1 ? lo.w : lo.z;
            const uint32_t v2 = i & 1 ? hi.y : hi.x;
            const uint32_t v3 = i & 1 ? hi.w : hi.z;
            return i & 4 ? (i & 2 ? v3 : v2) : (i & 2 ? v1 : v0);
        };
        const uint32_t oe = a & 15;
        const uint32_t oq = oe + 1 + 4*iqs; // at most 24, the last byte is at most 31
        const uint32_t sh = 8*(oq & 3);
        const uint32_t w1 = word(oq/4 + 1);
        q[0] = __funnelshift_r(word(oq/4), w1, sh);
        q[1] = __funnelshift_r(w1, word((oq + 7)/4), sh);
        e    = (word(oe/4) >> (8*(oe & 3))) & 0xFF;
    }

    sumi = 0;
    if constexpr (load == 3) {
        int neg = 0;
#pragma unroll
        for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
            const mxfp4_magnitudes m = mxfp4_split(q[l]);
            const int2             u = mxfp4_order(q8[l + 0], q8[l + 4]);

            sumi = ggml_cuda_dp4a(m.p[0], u.x, sumi);
            sumi = ggml_cuda_dp4a(m.p[1], u.y, sumi);
            neg  = ggml_cuda_dp4a(m.n[0], u.x, neg);
            neg  = ggml_cuda_dp4a(m.n[1], u.y, neg);
        }
        sumi -= neg;
        d = ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(bq8_1->ds);
        return;
    }
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        const int2 v = get_int_from_table_16(q[l], kvalues_mxfp4);

        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }

    d = ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(bq8_1->ds);
}

// the weights of one thread for one block: the values and the scale
template <int load>
struct mxfp4_raw {
    std::conditional_t<load == 3, mxfp4_magnitudes, int2> v[2];
    float d;
};

// the loads of vec_dot_mxfp4_q8_1_parts for load 1 and 3
template <int load>
static __device__ __forceinline__ mxfp4_raw<load> mxfp4_load(const block_mxfp4 * bq4, const int iqs) {
    static_assert(load == 1 || load == 3, "only for load 1 and 3");
    const uintptr_t  a  = (uintptr_t) bq4->qs + 4*iqs;
    const uint32_t * a0 = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t * a2 = (const uint32_t *) ((a + 7) & ~(uintptr_t) 3); // a0 + 1 if a is aligned
    const uint32_t   sh = 8*(a & 3);
    const uint32_t   w1 = a0[1];
    const uint32_t   q0 = __funnelshift_r(a0[0], w1,  sh);
    const uint32_t   q1 = __funnelshift_r(w1,    *a2, sh);
    mxfp4_raw<load> r;
    if constexpr (load == 3) {
        r.v[0] = mxfp4_split(q0);
        r.v[1] = mxfp4_split(q1);
    } else {
        r.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
        r.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    }
    r.d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f;
    return r;
}

template <int load>
static __device__ __forceinline__ float vec_dot_mxfp4_q8_1_aligned(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    float d;
    int   sumi;
    vec_dot_mxfp4_q8_1_parts<load>(vbq, bq8_1, kbx, iqs, d, sumi);
    return d * sumi;
}

// Single token kernel for sm_70/sm_72. Each warp computes rows_per_warp rows alone, with the dot product of
// mul_mat_vec_q: no shared memory, the q8_1 loads are shared by the rows, and short rows leave fewer threads idle.
// The partial sums are added in the order of mul_mat_vec_q, so the result is the same bit for bit.
// load: see vec_dot_mxfp4_q8_1_aligned, 0 = vec_dot of mul_mat_vec_q
// half_tail: the last iteration of a row needs only half of the threads (e.g. K = 768), so it computes two rows at once
template <ggml_type type, int rows_per_warp, int load = 0, bool half_tail = false>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_volta(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const float * x_bias_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const void    * GGML_CUDA_RESTRICT vx     = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy     = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids    = ids_ptr;
    const float   *                    x_bias = x_bias_ptr; // can be dst
    float         * GGML_CUDA_RESTRICT dst    = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;

    static_assert(load == 0 || type == GGML_TYPE_MXFP4, "aligned loads are only for MXFP4");
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = load == 0 ? get_vec_dot_q_cuda(type) :
        (load == 1 ? vec_dot_mxfp4_q8_1_aligned<1> : load == 2 ? vec_dot_mxfp4_q8_1_aligned<2> : vec_dot_mxfp4_q8_1_aligned<3>);

    const int      lane = threadIdx.x;
    const uint32_t row0 = (blockIdx.x*blockDim.y + threadIdx.y) * rows_per_warp;
    if (row0 >= nrows_dst) {
        return;
    }

    const bool     write_row   = lane < rows_per_warp && row0 + lane < nrows_dst;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;
    const int64_t  offset_dst  = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    if (ids && ids[channel_dst] < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (write_row) {
            dst[offset_dst + lane] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = ids ? (uint32_t) ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x  = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_dst*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    const int blocks_per_row_x = ncols_x / qk;
    const int kqs              = vdr * (lane % (qi/vdr));

    // One partial sum for each warp that mul_mat_vec_q has: its warp w adds the iterations w, w + nparts, ...
    // The parts rotate: the current one is always part[i][0]. This needs fewer registers than unrolling the loop by nparts,
    // with more than 64 registers per thread fewer warps fit in an SM.
    constexpr int nparts = calc_nwarps(type, 1, get_device_table_id());

    float part[rows_per_warp][nparts] = {{0.0f}};
    const auto rotate = [&](const int i, const float last) {
#pragma unroll
        for (int w = 0; w < nparts - 1; ++w) {
            part[i][w] = part[i][w + 1];
        }
        part[i][nparts - 1] = last;
    };

    static_assert(!half_tail || (type == GGML_TYPE_MXFP4 && rows_per_warp % 2 == 0), "half_tail is only for pairs of MXFP4 rows");
    const int blocks_full = half_tail ? blocks_per_row_x - blocks_per_iter/2 : blocks_per_row_x;

    int iter = 0;
    for (int kbx = lane / (qi/vdr); kbx < blocks_full; kbx += blocks_per_iter, ++iter) {
        const int kby = kbx * (qk/QK8_1);
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            float acc = part[i][0];
            // the last warp can have fewer rows
            if (i == 0 || row0 + i < nrows_dst) {
                acc += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
            rotate(i, acc);
        }
    }
    if constexpr (half_tail) {
        // lanes 0-15: row i, lanes 16-31: row i + 1, whose terms go to lanes 0-15, where mul_mat_vec_q adds them
        const int kbx = blocks_full + (lane % (WARP_SIZE/2)) / (qi/vdr);
#pragma unroll
        for (int i = 0; i < rows_per_warp; i += 2) {
            const int row  = i + lane / (WARP_SIZE/2);
            float     d    = 0.0f;
            int       sumi = 0;
            if (row0 + row < nrows_dst) {
                vec_dot_mxfp4_q8_1_parts<load>(vx, &y[kbx * (qk/QK8_1)], kbx_offset + row*stride_row_x + kbx, kqs, d, sumi);
            }
            float       acc0  = part[i + 0][0];
            float       acc1  = part[i + 1][0];
            const float d1    = __shfl_xor_sync(0xFFFFFFFF, d,    WARP_SIZE/2, WARP_SIZE);
            const int   sumi1 = __shfl_xor_sync(0xFFFFFFFF, sumi, WARP_SIZE/2, WARP_SIZE);
            if (lane < WARP_SIZE/2) {
                acc0 += d  * sumi;
                acc1 += d1 * sumi1;
            }
            rotate(i + 0, acc0);
            rotate(i + 1, acc1);
        }
        ++iter;
    }
    // complete the last turn, then part[i][w] is the sum of warp w
    for (; iter % nparts != 0; ++iter) {
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            rotate(i, part[i][0]);
        }
    }

    float sum[rows_per_warp];
#pragma unroll
    for (int i = 0; i < rows_per_warp; ++i) {
        sum[i] = part[i][0];
#pragma unroll
        for (int w = 1; w < nparts; ++w) {
            sum[i] += part[i][w];
        }
        sum[i] = warp_reduce_sum<WARP_SIZE>(sum[i]);
    }

    if (write_row) {
        float result = sum[lane];
        if (x_bias) {
            const uint32_t channel_bias = ids ? channel_x : channel_dst;
            result += x_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0 + lane];
        }
        dst[offset_dst + lane] = result;
    }
}

// mul_mat_vec_q_volta with half_tail for MXFP4 rows of 24 blocks (K = 768), where that kernel has more instructions around its loop than
// in it: a warp reads the row in one and a half iterations. Here
// - a warp computes groups*rows_per_group rows and reads the q8_1 values only once, they stay in registers
// - a row has 408 bytes, so for a thread the weights have the same alignment in every row, and its address is a constant offset
// - the loads of a group of rows are all issued before the first one is used
// - the sums of the rows of a group share the shuffles: a row needs only 1/2 of the threads after the first one, 1/4 after the second one
// The additions are those of mul_mat_vec_q_volta in the same order, so the result is the same bit for bit.
// Grid: (rows, used experts, tokens)
#define MXFP4_SHORT_BLOCKS 24

template <int rows_per_group, int groups>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_mxfp4_short(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr, const uint3 nchannels_y,
        const uint32_t stride_col_y, const uint32_t stride_col_dst, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint32_t ids_stride) {
    static_assert(rows_per_group == 2 || rows_per_group == 4 || rows_per_group == 8, "bad rows_per_group");
    constexpr int pairs     = rows_per_group/2;
    constexpr int row_bytes = MXFP4_SHORT_BLOCKS*sizeof(block_mxfp4);
    static_assert(row_bytes % 4 == 0, "the alignment must be the same for all rows");

    const uint8_t     * GGML_CUDA_RESTRICT vx  = (const uint8_t *) vx_ptr;
    const block_q8_1  * GGML_CUDA_RESTRICT vy  = (const block_q8_1 *) vy_ptr;
    const int32_t     * GGML_CUDA_RESTRICT ids = ids_ptr;
    float             * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int      lane    = threadIdx.x;
    const bool     high    = lane >= WARP_SIZE/2;
    const uint32_t channel = blockIdx.y;
    const uint32_t token   = blockIdx.z;
    const uint32_t row0    = (blockIdx.x*4 + threadIdx.y)*rows_per_group*groups;

    // the row of a group whose sum ends in this thread: bit 4 of the thread is the row of the pair, the next bits are the pair
    constexpr int bits_pair = pairs == 1 ? 0 : pairs == 2 ? 1 : 2;
    const int  pair_out  = (lane & (WARP_SIZE/2 - 1)) >> (4 - bits_pair);
    const bool write_row = (lane & ((WARP_SIZE/2 >> bits_pair) - 1)) == 0;

    float       * out    = dst + (size_t) token*stride_col_dst + channel*stride_channel_dst + row0 + 2*pair_out + high;
    const int32_t expert = ids[token*ids_stride + channel];
    if (expert < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (write_row) {
            for (int g = 0; g < groups; ++g) {
                out[g*rows_per_group] = 0.0f;
            }
        }
        return;
    }

    // the thread has 8 bytes of block kb[0] of all rows, and of block kb[1] of the odd rows (threads 16-31) or the even rows
    const int kqs   = 2*(lane % 2);
    const int kb[2] = { lane/2, WARP_SIZE/2 + (lane % (WARP_SIZE/2))/2 };

    struct source {
        // from vx in bytes: with pointers here the compiler does not know that they are global memory
        int64_t  e;
        int64_t  lo; // 2 words
        int64_t  hi; // the last word, lo + 4 if the data is aligned
        uint32_t sh;
        int      u[4];
        float    d;
    };
    source src[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int64_t       x = ((int64_t) expert*stride_channel_x + (int64_t) row0*MXFP4_SHORT_BLOCKS + kb[t])*sizeof(block_mxfp4);
        const block_q8_1  * y = vy + (size_t) token*stride_col_y + fastmodulo(channel, nchannels_y)*stride_channel_y + kb[t];
        const uintptr_t     a = (uintptr_t) vx + x + offsetof(block_mxfp4, qs) + 4*kqs;
        const int         * q = (const int *) y->qs + kqs;
        const int2         u0 = mxfp4_order(q[0], q[4]);
        const int2         u1 = mxfp4_order(q[1], q[5]);
        src[t].e    = x + offsetof(block_mxfp4, e);
        src[t].lo   = (int64_t) (( a      & ~(uintptr_t) 3) - (uintptr_t) vx);
        src[t].hi   = (int64_t) (((a + 7) & ~(uintptr_t) 3) - (uintptr_t) vx);
        src[t].sh   = 8*(a & 3);
        src[t].u[0] = u0.x;
        src[t].u[1] = u0.y;
        src[t].u[2] = u1.x;
        src[t].u[3] = u1.y;
        src[t].d    = __low2float(y->ds);
    }
    // the half iteration of the odd rows
    const int tail_bytes = high ? row_bytes : 0;
    src[1].e  += tail_bytes;
    src[1].lo += tail_bytes;
    src[1].hi += tail_bytes;

    struct raw {
        uint32_t w[3];
        uint32_t e;
    };
    const auto load = [&](const source & s, const int row) {
        const uint32_t * lo = (const uint32_t *) (vx + s.lo + row*row_bytes);
        const uint32_t * hi = (const uint32_t *) (vx + s.hi + row*row_bytes);
        return raw{ { lo[0], lo[1], hi[0] }, vx[s.e + row*row_bytes] };
    };
    // 0.0f + d*sumi, as in the first addition to a partial sum
    const auto dot = [](const source & s, const raw & r) {
        const mxfp4_magnitudes m0 = mxfp4_split(__funnelshift_r(r.w[0], r.w[1], s.sh));
        const mxfp4_magnitudes m1 = mxfp4_split(__funnelshift_r(r.w[1], r.w[2], s.sh));
        int pos = ggml_cuda_dp4a(m0.p[0], s.u[0], 0);
        int neg = ggml_cuda_dp4a(m0.n[0], s.u[0], 0);
        pos = ggml_cuda_dp4a(m0.p[1], s.u[1], pos);
        neg = ggml_cuda_dp4a(m0.n[1], s.u[1], neg);
        pos = ggml_cuda_dp4a(m1.p[0], s.u[2], pos);
        neg = ggml_cuda_dp4a(m1.n[0], s.u[2], neg);
        pos = ggml_cuda_dp4a(m1.p[1], s.u[3], pos);
        neg = ggml_cuda_dp4a(m1.n[1], s.u[3], neg);
        const float d = ggml_cuda_e8m0_to_fp32(r.e) * 0.5f * s.d;
        return 0.0f + d*(pos - neg);
    };

    for (int g = 0; g < groups; ++g) {
        raw full[rows_per_group];
        raw tail[pairs];
#pragma unroll
        for (int i = 0; i < pairs; ++i) {
            full[2*i + 0] = load(src[0], 2*i + 0);
            full[2*i + 1] = load(src[0], 2*i + 1);
            tail[i]       = load(src[1], 2*i);
        }

        // The sum of a row starts with (full[j] + tail[j]) + full[j + 16] for j < 16. The even row of a pair stays in threads 0-15,
        // the odd one goes to threads 16-31, which have its half iteration.
        float sum[pairs];
#pragma unroll
        for (int i = 0; i < pairs; ++i) {
            const float f0   = dot(src[0], full[2*i + 0]);
            const float f1   = dot(src[0], full[2*i + 1]);
            const float t    = dot(src[1], tail[i]);
            const float recv = __shfl_xor_sync(0xFFFFFFFF, high ? f0 : f1, WARP_SIZE/2, WARP_SIZE);
            sum[i] = high ? (recv + t) + f1 : (f0 + t) + recv;
        }
        int offset = WARP_SIZE/4;
#pragma unroll
        for (int n = pairs; n > 1; n /= 2) {
            const bool second = lane & offset;
#pragma unroll
            for (int i = 0; i < n/2; ++i) {
                // the pairs are separated from the highest bit of pair_out on
                const float a = sum[i];
                const float b = sum[i + n/2];
                sum[i] = (second ? b : a) + __shfl_xor_sync(0xFFFFFFFF, second ? a : b, offset, WARP_SIZE);
            }
            offset /= 2;
        }
#pragma unroll
        for (int o = WARP_SIZE/4 >> bits_pair; o > 0; o /= 2) {
            sum[0] += __shfl_xor_sync(0xFFFFFFFF, sum[0], o, WARP_SIZE);
        }
        if (write_row) {
            *out = sum[0];
        }

        out += rows_per_group;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            src[t].e  += rows_per_group*row_bytes;
            src[t].lo += rows_per_group*row_bytes;
            src[t].hi += rows_per_group*row_bytes;
        }
    }
}

// The weights of one thread for two dot products of 4 values of a Q8_0 block, as loaded from the memory.
template <int load>
struct q8_0_raw {
    uint32_t v[load == 0 ? 2 : load == 1 ? 4 : 3];
    float    d;
    uint32_t offset;
};

// A block has 34 bytes: the scale and 32 values, both only aligned to 2 bytes.
// load == 0: 4 loads of 2 bytes, load == 1: 2 loads of 8 bytes, load == 2: 3 loads of 4 bytes, always with one more load for the scale.
// Every load has at least one byte of the block, so nothing is read outside of the allocation.
template <int load>
static __device__ __forceinline__ q8_0_raw<load> q8_0_load(const block_q8_0 * b, const int iqs) {
    q8_0_raw<load> r;
    r.d      = b->d;
    r.offset = 0;
    if constexpr (load == 0) {
        r.v[0] = get_int_b2(b->qs, iqs);
        r.v[1] = get_int_b2(b->qs, iqs + 1);
    } else {
        const uintptr_t a = (uintptr_t) b->qs + 4*iqs;
        if constexpr (load == 1) {
            const uint2 lo = *(const uint2 *) ( a      & ~(uintptr_t) 7);
            const uint2 hi = *(const uint2 *) ((a + 7) & ~(uintptr_t) 7);
            r.v[0]   = lo.x;
            r.v[1]   = lo.y;
            r.v[2]   = hi.x;
            r.v[3]   = hi.y;
            r.offset = a & 7;
        } else {
            const uint32_t * p = (const uint32_t *) (a & ~(uintptr_t) 3);
            r.v[0]   = p[0];
            r.v[1]   = p[1];
            r.v[2]   = *(const uint32_t *) ((a + 7) & ~(uintptr_t) 3);
            r.offset = a & 3;
        }
    }
    return r;
}

// the same operations as vec_dot_q8_0_q8_1, so the result is the same bit for bit
template <int load>
static __device__ __forceinline__ float q8_0_dot(const q8_0_raw<load> & r, const block_q8_1 * b, const int iqs) {
    int v[2];
    if constexpr (load == 0) {
        v[0] = r.v[0];
        v[1] = r.v[1];
    } else {
        uint32_t w0 = r.v[0];
        uint32_t w1 = r.v[1];
        uint32_t w2 = r.v[2];
        if constexpr (load == 1) {
            const bool odd = r.offset & 4;
            w0 = odd ? r.v[1] : w0;
            w1 = odd ? r.v[2] : w1;
            w2 = odd ? r.v[3] : w2;
        }
        const uint32_t sh = 8*(r.offset & 3);
        v[0] = __funnelshift_r(w0, w1, sh);
        v[1] = __funnelshift_r(w1, w2, sh);
    }
    const int u[2] = { get_int_b4(b->qs, iqs), get_int_b4(b->qs, iqs + 1) };
    return vec_dot_q8_0_q8_1_impl<float, 2>(v, u, r.d, __low2half(b->ds));
}

// Single token Q8_0 kernel for sm_70/sm_72, see mul_mat_vec_q_volta. A warp has rows_per_warp rows, or warps_per_row warps share one row.
// The time of a row is mostly the latency of its loads. mul_mat_vec_q is fast if its loop has a multiple of 4 iterations (K = 4096, 12288):
// the compiler unrolls the loop by 4, then the loads of 4 iterations overlap. Other rows (K = 3072) do not get that.
// Here the weights of the next iterations are always loaded before the current one is used.
// load: see q8_0_load, ahead: number of iterations that are loaded in advance
// The terms are added in the order of mul_mat_vec_q, so the result is the same bit for bit.
template <int rows_per_warp, int warps_per_row, int load, int ahead>
__launch_bounds__(4*WARP_SIZE, rows_per_warp == 4 ? 6 : 8) // up to 80 or 64 registers
static __global__ void mul_mat_vec_q8_0_volta(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const float * x_bias_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x,
        const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst) {
    const void    * GGML_CUDA_RESTRICT vx     = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy     = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids    = ids_ptr;
    const float   *                    x_bias = x_bias_ptr; // can be dst
    float         * GGML_CUDA_RESTRICT dst    = dst_ptr;

    constexpr int nwarps          = 4;
    constexpr int blocks_per_iter = VDR_Q8_0_Q8_1_MMVQ*WARP_SIZE/QI8_0; // per warp
    constexpr int nparts          = calc_nwarps(GGML_TYPE_Q8_0, 1, get_device_table_id()); // see mul_mat_vec_q_volta
    constexpr int nparts_warp     = nparts/warps_per_row;
    constexpr int ngroups         = nwarps/warps_per_row;               // groups of warps that share rows
    static_assert(QK8_0 == QK8_1 && nparts % warps_per_row == 0 && nwarps % warps_per_row == 0, "bad number of warps");

    const int      lane = threadIdx.x;
    const int      warp = threadIdx.y % warps_per_row; // in the group
    const uint32_t row0 = (blockIdx.x*ngroups + threadIdx.y/warps_per_row)*rows_per_warp;
    if (row0 >= nrows_dst) {
        return;
    }

    const bool     write_row   = warp == 0 && lane < rows_per_warp && row0 + lane < nrows_dst;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t sample_dst  = blockIdx.z;
    const int64_t  offset_dst  = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    if (ids && ids[channel_dst] < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (write_row) {
            dst[offset_dst + lane] = 0.0f;
        }
        return;
    }

    const uint32_t channel_x = ids ? (uint32_t) ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    const uint32_t channel_y = ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    const uint32_t sample_x  = fastdiv(sample_dst, sample_ratio);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_dst*stride_sample_y + channel_y*stride_channel_y;
    const block_q8_0 * x = ((const block_q8_0 *) vx) + (int64_t) (sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x);

    constexpr int threads_per_block = QI8_0/VDR_Q8_0_Q8_1_MMVQ;
    const int     nblocks = ncols_x/QK8_0;
    const int     iqs     = VDR_Q8_0_Q8_1_MMVQ*(lane % threads_per_block);

    // the current sum of a row is always part[i][0], see mul_mat_vec_q_volta
    float part[rows_per_warp][nparts_warp] = {{0.0f}};
    const auto rotate = [&](const int i, const float last) {
#pragma unroll
        for (int w = 0; w < nparts_warp - 1; ++w) {
            part[i][w] = part[i][w + 1];
        }
        part[i][nparts_warp - 1] = last;
    };

    const auto row_exists = [&](const int i) { return i == 0 || row0 + i < nrows_dst; };

    constexpr int step = blocks_per_iter*warps_per_row;
    q8_0_raw<load> next[rows_per_warp][ahead > 0 ? ahead : 1];
    const auto fetch = [&](const int slot, const int kb) {
        if (kb < nblocks) {
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                if (row_exists(i)) {
                    next[i][slot] = q8_0_load<load>(x + i*stride_row_x + kb, iqs);
                }
            }
        }
    };

    int kb = warp*blocks_per_iter + lane/threads_per_block;
#pragma unroll
    for (int a = 0; a < ahead; ++a) {
        fetch(a, kb + a*step);
    }
    int iter = 0;
    for (; kb < nblocks; kb += step, ++iter) {
        q8_0_raw<load> cur[rows_per_warp];
        if constexpr (ahead == 0) {
            fetch(0, kb);
        }
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            cur[i] = next[i][0];
#pragma unroll
            for (int a = 0; a < ahead - 1; ++a) {
                next[i][a] = next[i][a + 1];
            }
        }
        if constexpr (ahead > 0) {
            fetch(ahead - 1, kb + ahead*step);
        }
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            float acc = part[i][0];
            if (row_exists(i)) {
                acc += q8_0_dot<load>(cur[i], &y[kb], iqs);
            }
            rotate(i, acc);
        }
    }
    // complete the last turn, then part[i][w] is the sum of the iterations warp + warps_per_row*w, + nparts, ...
    for (; iter % nparts_warp != 0; ++iter) {
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            rotate(i, part[i][0]);
        }
    }

    float sum[rows_per_warp];
    if constexpr (warps_per_row == 1) {
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            sum[i] = part[i][0];
#pragma unroll
            for (int w = 1; w < nparts; ++w) {
                sum[i] += part[i][w];
            }
        }
    } else {
        static_assert(rows_per_warp == 1, "a shared row needs rows_per_warp == 1");
        __shared__ float part_shared[ngroups][nparts][WARP_SIZE];
        const int group = threadIdx.y/warps_per_row;
        if (warp > 0) {
#pragma unroll
            for (int w = 0; w < nparts_warp; ++w) {
                part_shared[group][warp + warps_per_row*w][lane] = part[0][w];
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
        sum[0] = part[0][0];
#pragma unroll
        for (int w = 1; w < nparts; ++w) {
            sum[0] += w % warps_per_row == 0 ? part[0][w/warps_per_row] : part_shared[group][w][lane];
        }
    }
#pragma unroll
    for (int i = 0; i < rows_per_warp; ++i) {
        sum[i] = warp_reduce_sum<WARP_SIZE>(sum[i]);
    }

    if (write_row) {
        float result = sum[lane];
        if (x_bias) {
            const uint32_t channel_bias = ids ? channel_x : channel_dst;
            result += x_bias[sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0 + lane];
        }
        dst[offset_dst + lane] = result;
    }
}

typedef void (*mul_mat_vec_q8_0_volta_t)(
        const void *, const void *, const int32_t *, const float *, float *, uint32_t, uint32_t, uint3, uint32_t, uint3, uint32_t,
        uint32_t, uint32_t, uint3, uint32_t, uint32_t, uint32_t);

struct mmvq_q8_0_config {
    int rows_per_warp = 0; // 0: not in the list
    int warps_per_row = 0;
    int load          = 0;
    int ahead         = 0;

    mul_mat_vec_q8_0_volta_t kernel() const {
#define GGML_CUDA_Q8_0_KERNEL(R, W, L, A) \
        if (rows_per_warp == R && warps_per_row == W && load == L && ahead == A) { return mul_mat_vec_q8_0_volta<R, W, L, A>; }
#define GGML_CUDA_Q8_0_KERNELS(R, W, A) \
        GGML_CUDA_Q8_0_KERNEL(R, W, 0, A) GGML_CUDA_Q8_0_KERNEL(R, W, 1, A) GGML_CUDA_Q8_0_KERNEL(R, W, 2, A)
        GGML_CUDA_Q8_0_KERNELS(1, 1, 0) GGML_CUDA_Q8_0_KERNELS(1, 1, 1) GGML_CUDA_Q8_0_KERNELS(1, 1, 3)
        GGML_CUDA_Q8_0_KERNELS(1, 4, 0) GGML_CUDA_Q8_0_KERNELS(1, 4, 1) GGML_CUDA_Q8_0_KERNELS(1, 4, 3)
        GGML_CUDA_Q8_0_KERNELS(2, 1, 0) GGML_CUDA_Q8_0_KERNELS(2, 1, 1)
        GGML_CUDA_Q8_0_KERNELS(4, 1, 0) GGML_CUDA_Q8_0_KERNELS(4, 1, 1)
#undef GGML_CUDA_Q8_0_KERNELS
#undef GGML_CUDA_Q8_0_KERNEL
        return nullptr;
    }
};

// GGML_CUDA_VOLTA_Q8_0_KERNEL: comma separated list of K[xM]:rows_per_warp:warps_per_row:load:ahead for mul_mat_vec_q8_0_volta.
// The first entry with this K (0: any) and at most as many rows M is used. rows_per_warp = 0 is mul_mat_vec_q.
// Without a match GGML_CUDA_VOLTA_MMVQ_Q8_0 decides. A '!' in front of the list uses it on all NVIDIA GPUs, for tests.
// It is read for each operation, so that test-backend-ops can compare values without loading the weights again.
// returns false if there is no match
static bool mmvq_volta_q8_0_config(const int64_t ncols, const int64_t nrows, const bool volta, mmvq_q8_0_config & config) {
    const char * s = getenv("GGML_CUDA_VOLTA_Q8_0_KERNEL");
    if (s == nullptr || *s == '\0') {
        return false;
    }
    if (*s == '!') {
        ++s;
    } else if (!volta) {
        return false;
    }
    const char * list = s;
    while (true) {
        long k = 0, m = 0;
        int  len = 0;
        if (sscanf(s, "%ld%n", &k, &len) != 1) {
            break;
        }
        s += len;
        if (*s == 'x') {
            if (sscanf(s, "x%ld%n", &m, &len) != 1) {
                break;
            }
            s += len;
        }
        mmvq_q8_0_config c;
        if (sscanf(s, ":%d:%d:%d:%d%n", &c.rows_per_warp, &c.warps_per_row, &c.load, &c.ahead, &len) != 4 ||
                (c.rows_per_warp != 0 && c.kernel() == nullptr)) {
            break;
        }
        s += len;
        if (*s != '\0' && *s != ',') {
            break;
        }
        if ((k == 0 || k == ncols) && nrows >= m) {
            config = c;
            return true;
        }
        if (*s == '\0') {
            return false;
        }
        ++s;
    }
    static bool warned = false;
    if (!warned) {
        GGML_LOG_WARN("%s: bad GGML_CUDA_VOLTA_Q8_0_KERNEL '%s', it is ignored\n", __func__, list);
        warned = true;
    }
    return false;
}

// GGML_CUDA_VOLTA_Q8_0_COLS: kernel for 2 to 8 columns that adds the partial sums in the order of a single column, so every column has the
// result of a batch with one token bit for bit. mul_mat_vec_q changes from 4 to 2 warps per block at 5 columns, which also changes that order.
// The rows of a block share the loads of the columns, and the columns share the loads of the weights.
template <int rows_per_block, int ncols_dst>
__launch_bounds__(calc_nwarps(GGML_TYPE_Q8_0, 1, get_device_table_id())*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q8_0_cols(
        const void * vx_ptr, const void * vy_ptr, float * dst_ptr, const uint32_t ncols_x, const uint32_t nrows_dst,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    const block_q8_0 * GGML_CUDA_RESTRICT x   = (const block_q8_0 *) vx_ptr;
    const block_q8_1 * GGML_CUDA_RESTRICT y   = (const block_q8_1 *) vy_ptr;
    float            * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qi  = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi;
    constexpr int vdr = get_vdr_mmvq(GGML_TYPE_Q8_0);
    static_assert(vdr == 2, "bad vdr");
    constexpr int nwarps          = calc_nwarps(GGML_TYPE_Q8_0, 1, get_device_table_id()); // see mul_mat_vec_q_volta
    constexpr int blocks_per_iter = vdr*nwarps*WARP_SIZE/qi;

    const int      lane = threadIdx.x;
    const int      warp = threadIdx.y;
    const int      tid  = WARP_SIZE*warp + lane;
    const int      kqs  = vdr*(tid % (qi/vdr));
    const uint32_t row0 = blockIdx.x*rows_per_block;

    float sum[ncols_dst][rows_per_block] = {{0.0f}};

    const int blocks_per_row = ncols_x/QK8_0;
    for (int kbx = tid/(qi/vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        q8_0_raw<0> w[rows_per_block];
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            // the last block can have fewer rows
            w[i] = q8_0_load<0>(x + (int64_t) (row0 + i < nrows_dst ? row0 + i : row0)*stride_row_x + kbx, kqs);
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const block_q8_1 * b    = y + j*stride_col_y + kbx;
            const int          u[2] = { get_int_b4(b->qs, kqs), get_int_b4(b->qs, kqs + 1) };
            const half2        ds   = b->ds;
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                const int v[2] = { (int) w[i].v[0], (int) w[i].v[1] };
                sum[j][i] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, w[i].d, __low2half(ds));
            }
        }
    }

    __shared__ float shared[nwarps - 1][ncols_dst][rows_per_block][WARP_SIZE];
    if (warp > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                shared[warp - 1][j][i][lane] = sum[j][i];
            }
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        float result = 0.0f;
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
            float cur = sum[j][i];
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) {
                cur += shared[l][j][i][lane];
            }
            cur    = warp_reduce_sum<WARP_SIZE>(cur);
            result = lane == i ? cur : result;
        }
        if (lane < rows_per_block && row0 + lane < nrows_dst) {
            dst[(int64_t) j*stride_col_dst + row0 + lane] = result;
        }
    }
}

typedef void (*mul_mat_vec_q8_0_cols_t)(const void *, const void *, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

template <int R>
static mul_mat_vec_q8_0_cols_t mmvq_q8_0_cols_kernel(const int ncols) {
    switch (ncols) {
        case 2: return mul_mat_vec_q8_0_cols<R, 2>;
        case 3: return mul_mat_vec_q8_0_cols<R, 3>;
        case 4: return mul_mat_vec_q8_0_cols<R, 4>;
        case 5: return mul_mat_vec_q8_0_cols<R, 5>;
        case 6: return mul_mat_vec_q8_0_cols<R, 6>;
        case 7: return mul_mat_vec_q8_0_cols<R, 7>;
        case 8: return mul_mat_vec_q8_0_cols<R, 8>;
        default: GGML_ABORT("fatal error");
    }
}

// GGML_CUDA_VOLTA_Q8_0_COLS: list of columns:rows with the rows per CUDA block (1, 2 or 4, 0 = mul_mat_vec_q) from that number of columns on,
// for example 2:2,5:4. Without it, or with less columns than its first entry, mul_mat_vec_q is used. A minus before the list is only for
// tests, it also enables the kernel on other GPUs. It is read for each operation, so that a test can compare values without loading the weights again.
static int mmvq_volta_q8_0_cols_rows(const int ncols, const bool volta) {
    const char * env = getenv("GGML_CUDA_VOLTA_Q8_0_COLS");
    if (env == nullptr || *env == '\0') {
        return 0;
    }
    if (*env == '-') {
        ++env;
    } else if (!volta) {
        return 0;
    }
    int res = 0;
    for (const char * p = env; *p != '\0';) {
        int c = 0, r = 0, len = 0;
        if (sscanf(p, "%d:%d%n", &c, &r, &len) != 2 || (p[len] != ',' && p[len] != '\0') || c < 2 || (r != 0 && r != 1 && r != 2 && r != 4)) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("%s: bad list GGML_CUDA_VOLTA_Q8_0_COLS=%s, using the default\n", __func__, env);
                warned = true;
            }
            return 0;
        }
        if (ncols >= c) {
            res = r;
        }
        p += len + (p[len] == ',');
    }
    return res;
}

bool ggml_cuda_should_use_mmvq_q8_0_cols(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        dst->ne[2]*dst->ne[3] == 1 && src1->ne[1] >= 2 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE &&
        mmvq_volta_q8_0_cols_rows(src1->ne[1], cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING) > 0;
}

// MUL_MAT_ID with a few tokens where the tokens that use the same expert share the loads of its weights. Every token has the result of a
// batch with one token bit for bit (mul_mat_vec_q_volta). There is no pass before this one that sorts the ids: the first token with an expert
// computes it for all tokens, and the blocks of the others end after reading the ids.
// Grid: (rows, used experts, tokens). A warp computes rows_per_warp rows at once, and MMVQ_MOE_SHARED_LOOPS times that in turn,
// with up to max_cols columns per read of the weights.
#define MMVQ_MOE_SHARED_LOOPS 4

template <int ncols, int rows_per_warp, bool half_tail, int load>
static __device__ __forceinline__ void mul_mat_vec_q_moe_shared_rows(
        const block_mxfp4 * __restrict__ x, const block_q8_1 * const (&y)[ncols], float * const (&dst)[ncols],
        const int blocks_per_row, const uint32_t stride_row_x, const int nrows) {
    constexpr int qi              = ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qi;
    constexpr int vdr             = get_vdr_mmvq(GGML_TYPE_MXFP4);
    constexpr int blocks_per_iter = vdr*WARP_SIZE/qi;
    constexpr int nparts          = calc_nwarps(GGML_TYPE_MXFP4, 1, get_device_table_id()); // see mul_mat_vec_q_volta
    static_assert(rows_per_warp % 2 == 0, "half_tail is only for pairs of rows");

    const int lane = threadIdx.x;
    const int kqs  = vdr*(lane % (qi/vdr));

    float part[ncols][rows_per_warp][nparts] = {{{0.0f}}};
    const auto rotate = [&](const int j, const int i, const float last) {
#pragma unroll
        for (int w = 0; w < nparts - 1; ++w) {
            part[j][i][w] = part[j][i][w + 1];
        }
        part[j][i][nparts - 1] = last;
    };

    struct column {
        int   q[4];
        float d;
    };
    const auto load_column = [&](const int j, const int kb) {
        const block_q8_1 * b = y[j] + kb;
        const int        * q = (const int *) b->qs + kqs;
        if constexpr (load == 3) {
            const int2 u0 = mxfp4_order(q[0], q[4]);
            const int2 u1 = mxfp4_order(q[1], q[5]);
            return column{ { u0.x, u0.y, u1.x, u1.y }, __low2float(b->ds) };
        } else {
            return column{ { q[0], q[1], q[4], q[5] }, __low2float(b->ds) };
        }
    };
    const auto dot = [&](const mxfp4_raw<load> & r, const column & c, float & d, int & sumi) {
        d = r.d * c.d;
        if constexpr (load == 3) { // c.q is in the order of the weights
            int neg = 0;
            sumi    = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                sumi = ggml_cuda_dp4a(r.v[l/2].p[l%2], c.q[l], sumi);
                neg  = ggml_cuda_dp4a(r.v[l/2].n[l%2], c.q[l], neg);
            }
            sumi -= neg;
            return;
        } else {
            sumi = ggml_cuda_dp4a(r.v[0].x, c.q[0], 0);
            sumi = ggml_cuda_dp4a(r.v[0].y, c.q[2], sumi);
            sumi = ggml_cuda_dp4a(r.v[1].x, c.q[1], sumi);
            sumi = ggml_cuda_dp4a(r.v[1].y, c.q[3], sumi);
        }
    };

    const int blocks_full = half_tail ? blocks_per_row - blocks_per_iter/2 : blocks_per_row;

    int iter = 0;
    for (int kb = lane/(qi/vdr); kb < blocks_full; kb += blocks_per_iter, ++iter) {
        column c[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            c[j] = load_column(j, kb);
        }
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            // the last warp can have fewer rows
            const bool valid = i == 0 || i < nrows;
            const mxfp4_raw<load> r = mxfp4_load<load>(x + (valid ? i : 0)*stride_row_x + kb, kqs);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float d;
                int   sumi;
                dot(r, c[j], d, sumi);
                float acc = part[j][i][0];
                acc += d * sumi;
                rotate(j, i, acc);
            }
        }
    }
    if constexpr (half_tail) {
        // lanes 0-15: row i, lanes 16-31: row i + 1, whose terms go to lanes 0-15, where mul_mat_vec_q adds them
        const int kb = blocks_full + (lane % (WARP_SIZE/2))/(qi/vdr);
        column c[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            c[j] = load_column(j, kb);
        }
#pragma unroll
        for (int i = 0; i < rows_per_warp; i += 2) {
            const int       row = i + lane/(WARP_SIZE/2);
            const mxfp4_raw<load> r = mxfp4_load<load>(x + (row < nrows ? row : 0)*stride_row_x + kb, kqs);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float d;
                int   sumi;
                dot(r, c[j], d, sumi);
                float       acc0  = part[j][i + 0][0];
                float       acc1  = part[j][i + 1][0];
                const float d1    = __shfl_xor_sync(0xFFFFFFFF, d,    WARP_SIZE/2, WARP_SIZE);
                const int   sumi1 = __shfl_xor_sync(0xFFFFFFFF, sumi, WARP_SIZE/2, WARP_SIZE);
                if (lane < WARP_SIZE/2) {
                    acc0 += d  * sumi;
                    acc1 += d1 * sumi1;
                }
                rotate(j, i + 0, acc0);
                rotate(j, i + 1, acc1);
            }
        }
        ++iter;
    }
    // complete the last turn, then part[j][i][w] is the sum of warp w of mul_mat_vec_q
    for (; iter % nparts != 0; ++iter) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_warp; ++i) {
                rotate(j, i, part[j][i][0]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        float result = 0.0f;
#pragma unroll
        for (int i = 0; i < rows_per_warp; ++i) {
            float sum = part[j][i][0];
#pragma unroll
            for (int w = 1; w < nparts; ++w) {
                sum += part[j][i][w];
            }
            sum    = warp_reduce_sum<WARP_SIZE>(sum);
            result = lane == i ? sum : result;
        }
        if (lane < rows_per_warp && lane < nrows) {
            dst[j][lane] = result;
        }
    }
}

template <int max_cols, int rows_per_warp, bool half_tail, int load>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void mul_mat_vec_q_moe_shared(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ids_stride) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;

    constexpr int rows_all = rows_per_warp*MMVQ_MOE_SHARED_LOOPS;
    static_assert(rows_all <= WARP_SIZE, "too many rows");

    const int      lane      = threadIdx.x;
    const int      slot      = blockIdx.y;
    const int      token     = blockIdx.z;
    const int      n_slots   = gridDim.y;
    const int      n_tokens  = gridDim.z;
    const uint32_t row_first = (blockIdx.x*blockDim.y + threadIdx.y)*rows_all;
    if (row_first >= nrows_dst) {
        return;
    }

    // one lane per used expert
    int32_t id_lane[MMVQ_MAX_BATCH_SIZE];
#pragma unroll
    for (int t = 0; t < MMVQ_MAX_BATCH_SIZE; ++t) {
        id_lane[t] = t < n_tokens && lane < n_slots ? ids[t*ids_stride + lane] : -1;
    }
    const int32_t id = ids[token*ids_stride + slot];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (lane < rows_all && row_first + lane < nrows_dst) {
            dst_ptr[(int64_t) token*stride_col_dst + slot*stride_channel_dst + row_first + lane] = 0.0f;
        }
        return;
    }

    // An expert can be more than once in a token (not in a model): then the n-th one goes with the n-th one of the other tokens.
    const uint32_t mask_own = __ballot_sync(0xFFFFFFFF, lane < n_slots && ids[token*ids_stride + (lane < n_slots ? lane : 0)] == id);
    const int      rank     = __popc(mask_own & ((1u << slot) - 1));

    uint64_t cols   = 0; // token + 8*slot of every column, 8 bits each
    int      n_cols = 0;
    bool     owner  = true;
#pragma unroll
    for (int t = 0; t < MMVQ_MAX_BATCH_SIZE; ++t) {
        uint32_t mask = __ballot_sync(0xFFFFFFFF, id_lane[t] == id);
        for (int k = 0; k < rank; ++k) {
            mask &= mask - 1;
        }
        if (mask != 0) {
            owner = owner && t >= token;
            cols |= (uint64_t) (t + 8*(__ffs(mask) - 1)) << (8*n_cols);
            ++n_cols;
        }
    }
    if (!owner) {
        return;
    }

    const int blocks_per_row = ncols_x/ggml_cuda_type_traits<GGML_TYPE_MXFP4>::qk;

    for (uint32_t row0 = row_first; row0 < row_first + rows_all && row0 < nrows_dst; row0 += rows_per_warp) {
        const block_mxfp4 * x     = (const block_mxfp4 *) vx_ptr + (int64_t) id*stride_channel_x + (int64_t) row0*stride_row_x;
        const int           nrows = nrows_dst - row0;

        const auto run = [&](auto n_tag, const int first) {
            constexpr int n = decltype(n_tag)::value;
            const block_q8_1 * y[n];
            float            * dst[n];
#pragma unroll
            for (int j = 0; j < n; ++j) {
                const uint32_t col = (uint32_t) (cols >> (8*(first + j))) & 0xFF;
                const uint32_t t   = col & 7;
                const uint32_t s   = col >> 3;
                y[j]   = (const block_q8_1 *) vy_ptr + t*stride_col_y + fastmodulo(s, nchannels_y)*stride_channel_y;
                dst[j] = dst_ptr + (int64_t) t*stride_col_dst + s*stride_channel_dst + row0;
            }
            mul_mat_vec_q_moe_shared_rows<n, rows_per_warp, half_tail, load>(x, y, dst, blocks_per_row, stride_row_x, nrows);
        };

        int first = 0;
        if constexpr (max_cols >= 4) {
            for (; n_cols - first >= 4; first += 4) {
                run(std::integral_constant<int, 4>{}, first);
            }
        }
        if constexpr (max_cols >= 2) {
            for (; n_cols - first >= 2; first += 2) {
                run(std::integral_constant<int, 2>{}, first);
            }
        }
        for (; first < n_cols; ++first) {
            run(std::integral_constant<int, 1>{}, first);
        }
    }
}

// GGML_CUDA_VOLTA_MOE_SHARED=N[:C]: MXFP4 MUL_MAT_ID with 2 to N tokens (up to 8) runs mul_mat_vec_q_moe_shared, with up to C columns per read
// of the weights (1, 2 or 4, default 2). It has priority over GGML_CUDA_VOLTA_MMQ_FP16 and GGML_CUDA_VOLTA_MOE_TOKENS.
// -N is only for tests, it also enables the kernel on other GPUs. It is read for each operation, see GGML_CUDA_VOLTA_Q8_0_COLS.
static int mmvq_volta_moe_shared_cols(const int64_t n_tokens, const bool volta) {
    const char * env = getenv("GGML_CUDA_VOLTA_MOE_SHARED");
    if (env == nullptr || *env == '\0' || n_tokens < 2 || n_tokens > MMVQ_MAX_BATCH_SIZE) {
        return 0;
    }
    int n = 0, c = 2;
    if (sscanf(env, "%d:%d", &n, &c) < 1 || (c != 1 && c != 2 && c != 4)) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: bad value GGML_CUDA_VOLTA_MOE_SHARED=%s, not used\n", __func__, env);
            warned = true;
        }
        return 0;
    }
    if (n > 0 && !volta) {
        return 0;
    }
    return n_tokens <= std::abs(n) ? c : 0;
}

bool ggml_cuda_should_use_mmvq_moe_shared(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    const bool volta = cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && src0->type == GGML_TYPE_MXFP4 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[3] == 1 && src1->ne[3] == 1 && ids->ne[0] <= WARP_SIZE && mmvq_volta_moe_shared_cols(ids->ne[1], volta) > 0;
}

// Rows per warp of mul_mat_vec_q_volta for a weight type, 0: use mul_mat_vec_q.
// GGML_CUDA_VOLTA_MMVQ_<type> = 0, 1, 2 or 4, read once per process.
static int mmvq_volta_rows_per_warp(const ggml_type type) {
    const auto read = [](const char * name, const int rows_default) {
        const char * env = getenv(name);
        if (env == nullptr) {
            return rows_default;
        }
        const std::string val = env;
        if (val == "0" || val == "1" || val == "2" || val == "4") {
            return val[0] - '0';
        }
        GGML_LOG_WARN("%s: %s must be 0, 1, 2 or 4, using %d\n", __func__, name, rows_default);
        return rows_default;
    };
    switch (type) {
        case GGML_TYPE_Q8_0: {
            static const int rows = read("GGML_CUDA_VOLTA_MMVQ_Q8_0", 1);
            return rows;
        }
        case GGML_TYPE_MXFP4: {
            static const int rows = read("GGML_CUDA_VOLTA_MMVQ_MXFP4", 2);
            return rows;
        }
        case GGML_TYPE_Q5_P:
        case GGML_TYPE_Q6_P: {
            static const int rows = read("GGML_CUDA_VOLTA_MMVQ_QP", 1);
            return rows;
        }
        default:
            return 0;
    }
}

// GGML_CUDA_VOLTA_MXFP4_LOAD: how mul_mat_vec_q_volta loads MXFP4 weights, 0 = bytes (default), 1 = 4 bytes, 2 = 16 bytes,
// 3 = 4 bytes and fewer instructions to decode them, also for GGML_CUDA_VOLTA_MOE_SHARED. The result is the same.
// It is read for each operation, so that a benchmark can compare them. Below 0: mul_mat_vec_q_volta on all NVIDIA GPUs, for tests.
static int mmvq_volta_mxfp4_load(bool * force = nullptr) {
    const char * env = getenv("GGML_CUDA_VOLTA_MXFP4_LOAD");
    const int value = env != nullptr ? abs(atoi(env)) : 0;
    if (force != nullptr) {
        *force = env != nullptr && atoi(env) < 0;
    }
    if (value < 0 || value > 3) {
        GGML_LOG_WARN("%s: GGML_CUDA_VOLTA_MXFP4_LOAD must be 0, 1, 2 or 3, using 0\n", __func__);
        return 0;
    }
    return value;
}

// GGML_CUDA_VOLTA_MXFP4_TAIL=1: mul_mat_vec_q_volta computes the half empty last iteration of two rows at once, 0 = default
static bool mmvq_volta_mxfp4_tail() {
    static const bool tail = [] {
        const char * env = getenv("GGML_CUDA_VOLTA_MXFP4_TAIL");
        return env != nullptr && atoi(env) != 0;
    }();
    return tail;
}

// GGML_CUDA_VOLTA_MXFP4_SHORT=R:N: MUL_MAT_ID with K = 768 and up to 8 tokens uses mul_mat_vec_q_mxfp4_short with R rows per group
// (2, 4 or 8) and N groups per warp (1, 2, 4 or 8). 0 = default, off. Read for each operation, so that a benchmark can compare them.
// R below 0: on all NVIDIA GPUs, for tests.
static bool mmvq_volta_mxfp4_short(const bool volta, int & rows, int & groups) {
    const char * env = getenv("GGML_CUDA_VOLTA_MXFP4_SHORT");
    if (env == nullptr || atoi(env) == 0) {
        return false;
    }
    groups = 4;
    const int n = sscanf(env, "%d:%d", &rows, &groups);
    const bool force = rows < 0;
    rows = abs(rows);
    if (n < 1 || (rows != 2 && rows != 4 && rows != 8) || (groups != 1 && groups != 2 && groups != 4 && groups != 8)) {
        GGML_LOG_WARN("%s: GGML_CUDA_VOLTA_MXFP4_SHORT must be rows:groups, rows 2, 4 or 8, groups 1, 2, 4 or 8\n", __func__);
        return false;
    }
    return volta || force;
}

// GGML_CUDA_VOLTA_MOE_TOKENS=N: MUL_MAT_ID with 2 to N tokens (the verification of a draft) runs the kernel of one token for
// every token. The experts of the tokens differ, so there is little to share, and the result is the same as without a draft.
// 0 = default, use mul_mat_vec_q_moe
static int mmvq_volta_moe_tokens() {
    static const int n = [] {
        const char * env = getenv("GGML_CUDA_VOLTA_MOE_TOKENS");
        return env != nullptr ? atoi(env) : 0;
    }();
    return n;
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if constexpr (type == GGML_TYPE_MXFP4) {
        int rows   = 0;
        int groups = 0;
        const bool volta = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
        if (has_ids && blocks_per_row_x == MXFP4_SHORT_BLOCKS && stride_row_x == MXFP4_SHORT_BLOCKS && type_dst == GGML_TYPE_F32 &&
                nsamples_dst == 1 && GGML_CUDA_CC_IS_NVIDIA(cc) &&
                !fusion.gate && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale && !fusion.shared_up && !fusion.x_bias &&
                mmvq_volta_mxfp4_short(volta, rows, groups) && nrows_dst % (4*rows*groups) == 0) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                dim3(nrows_dst/(4*rows*groups), nchannels_dst, ncols_dst), dim3(warp_size, 4, 1), 0, stream);
            const auto launch = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, ids, (float *) dst, nchannels_y_fd, (uint32_t) stride_col_y,
                    (uint32_t) stride_col_dst, (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst,
                    (uint32_t) ids_stride);
            };
            switch (10*rows + groups) {
                case 21: launch(mul_mat_vec_q_mxfp4_short<2, 1>); break;
                case 22: launch(mul_mat_vec_q_mxfp4_short<2, 2>); break;
                case 24: launch(mul_mat_vec_q_mxfp4_short<2, 4>); break;
                case 28: launch(mul_mat_vec_q_mxfp4_short<2, 8>); break;
                case 41: launch(mul_mat_vec_q_mxfp4_short<4, 1>); break;
                case 42: launch(mul_mat_vec_q_mxfp4_short<4, 2>); break;
                case 44: launch(mul_mat_vec_q_mxfp4_short<4, 4>); break;
                case 48: launch(mul_mat_vec_q_mxfp4_short<4, 8>); break;
                case 81: launch(mul_mat_vec_q_mxfp4_short<8, 1>); break;
                case 82: launch(mul_mat_vec_q_mxfp4_short<8, 2>); break;
                case 84: launch(mul_mat_vec_q_mxfp4_short<8, 4>); break;
                case 88: launch(mul_mat_vec_q_mxfp4_short<8, 8>); break;
                default: GGML_ABORT("fatal error");
            }
            return;
        }
    }

    if (has_ids && ncols_dst > 1) {
        if constexpr (type == GGML_TYPE_MXFP4) {
            const bool volta     = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
            const bool no_fusion = !fusion.gate && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale && !fusion.shared_up && !fusion.x_bias;
            const int  max_cols  = no_fusion && type_dst == GGML_TYPE_F32 && nchannels_dst <= WARP_SIZE && GGML_CUDA_CC_IS_NVIDIA(cc) ?
                mmvq_volta_moe_shared_cols(ncols_dst, volta) : 0;
            if (max_cols > 0) {
                constexpr int rows = 2;
                const int  rows_per_block = 4*rows*MMVQ_MOE_SHARED_LOOPS;
                const bool half_tail      = blocks_per_row_x % blocks_per_iter_1warp == blocks_per_iter_1warp/2;
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                    dim3((nrows_dst + rows_per_block - 1)/rows_per_block, nchannels_dst, ncols_dst), dim3(warp_size, 4, 1), 0, stream);
                const auto launch = [&](auto kernel) {
                    ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, ids, (float *) dst, (uint32_t) ncols_x, (uint32_t) nrows_dst, nchannels_y_fd,
                        (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst, (uint32_t) stride_channel_x, (uint32_t) stride_channel_y,
                        (uint32_t) stride_channel_dst, (uint32_t) ids_stride);
                };
                const int load = mmvq_volta_mxfp4_load();
                switch (2*max_cols + half_tail) {
                    case 2: load == 3 ? launch(mul_mat_vec_q_moe_shared<1, rows, false, 3>) : launch(mul_mat_vec_q_moe_shared<1, rows, false, 1>); break;
                    case 3: load == 3 ? launch(mul_mat_vec_q_moe_shared<1, rows, true, 3>) : launch(mul_mat_vec_q_moe_shared<1, rows, true, 1>);  break;
                    case 4: load == 3 ? launch(mul_mat_vec_q_moe_shared<2, rows, false, 3>) : launch(mul_mat_vec_q_moe_shared<2, rows, false, 1>); break;
                    case 5: load == 3 ? launch(mul_mat_vec_q_moe_shared<2, rows, true, 3>) : launch(mul_mat_vec_q_moe_shared<2, rows, true, 1>);  break;
                    case 8: load == 3 ? launch(mul_mat_vec_q_moe_shared<4, rows, false, 3>) : launch(mul_mat_vec_q_moe_shared<4, rows, false, 1>); break;
                    case 9: load == 3 ? launch(mul_mat_vec_q_moe_shared<4, rows, true, 3>) : launch(mul_mat_vec_q_moe_shared<4, rows, true, 1>);  break;
                    default: GGML_ABORT("fatal error");
                }
                return;
            }
            if (volta && no_fusion && type_dst == GGML_TYPE_F32 && ncols_dst <= mmvq_volta_moe_tokens()) {
                for (int i = 0; i < ncols_dst; ++i) {
                    mul_mat_vec_q_switch_ncols_dst<type>(
                        vx, (const block_q8_1 *) vy + (int64_t) i*stride_col_y, ids + (int64_t) i*ids_stride, fusion,
                        (float *) dst + (int64_t) i*stride_col_dst, type_dst, ncols_x, nrows_x, 1, nrows_dst,
                        stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst,
                        stride_channel_x, stride_channel_y, stride_channel_dst,
                        nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
                }
                return;
            }
        }

        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    [[maybe_unused]] bool qp_warps = false;
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q5_P || type == GGML_TYPE_Q6_P) {
        const bool volta         = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING;
        // the only fusion of this kernel is an F32 bias (MUL_MAT + ADD)
        const bool bias_only     = !fusion.gate && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale && !fusion.shared_up &&
            (!fusion.x_bias || fusion.x_bias_type == GGML_TYPE_F32);
        bool force = false; // for tests
        if (type == GGML_TYPE_MXFP4) {
            mmvq_volta_mxfp4_load(&force);
        }
        if (type == GGML_TYPE_Q5_P || type == GGML_TYPE_Q6_P) {
            static const bool force_qp = getenv("GGML_CUDA_VOLTA_MMVQ_QP_FORCE") != nullptr;
            force = force_qp;
            // GGML_CUDA_VOLTA_MMVQ_QP_WARPS=1: mul_mat_vec_q with only the warps that have weights to read, 0 = default
            const char * env_warps = getenv("GGML_CUDA_VOLTA_MMVQ_QP_WARPS");
            qp_warps = env_warps != nullptr && atoi(env_warps) != 0 && (volta || (force && GGML_CUDA_CC_IS_NVIDIA(cc))) &&
                mmvq_qp_warps(type, ncols_dst, table_id);
        }
        int        rows_per_warp = !qp_warps && (volta || (force && GGML_CUDA_CC_IS_NVIDIA(cc))) && ncols_dst == 1 && type_dst == GGML_TYPE_F32 && bias_only ? mmvq_volta_rows_per_warp(type) : 0;

        if constexpr (type == GGML_TYPE_Q8_0) {
            mmvq_q8_0_config config;
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && ncols_dst == 1 && type_dst == GGML_TYPE_F32 && bias_only &&
                    mmvq_volta_q8_0_config(ncols_x, nrows_dst, volta, config)) {
                if (config.rows_per_warp > 0) {
                    const int  rows_per_block = 4/config.warps_per_row*config.rows_per_warp;
                    const dim3 block_nums((nrows_dst + rows_per_block - 1) / rows_per_block, nchannels_dst, nsamples_dst);
                    const dim3 block_dims(warp_size, 4, 1);
                    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
                    ggml_cuda_kernel_launch(config.kernel(), launch_params,
                        vx, vy, ids, (const float *) fusion.x_bias, (float *) dst, (uint32_t) ncols_x, (uint32_t) nrows_dst, nchannels_y_fd,
                        (uint32_t) stride_row_x, channel_ratio_fd, (uint32_t) stride_channel_x,
                        (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst, sample_ratio_fd,
                        (uint32_t) stride_sample_x, (uint32_t) stride_sample_y, (uint32_t) stride_sample_dst);
                    return;
                }
                rows_per_warp = 0;
            }
        }

        // A warp walks the whole row alone: with few rows (e.g. 24 or 72) the GPU is not full and mul_mat_vec_q is faster.
        constexpr int nwarps   = 4;
        const int64_t nrows    = (int64_t) nrows_dst*nchannels_dst*nsamples_dst;
        const int64_t min_rows = (int64_t) 4*nwarps*rows_per_warp*ggml_cuda_info().devices[device].nsm;

        // Q8_0 on Xavier: mul_mat_vec_q is faster when its CUDA block reads the row in one pass or in a multiple of 4 passes
        // (K = 768, 4096 and 12288, against 1536 and 3072). The compiler unrolls its loop by 4, see mul_mat_vec_q8_0_volta.
        const int  blocks_per_pass = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const bool keep_default    = type == GGML_TYPE_Q8_0 &&
            (blocks_per_row_x <= blocks_per_pass || blocks_per_row_x % (4*blocks_per_pass) == 0);

        if (rows_per_warp > 0 && nrows >= min_rows && !keep_default) {
            const int  rows_per_block = nwarps*rows_per_warp;
            const dim3 block_nums((nrows_dst + rows_per_block - 1) / rows_per_block, nchannels_dst, nsamples_dst);
            const dim3 block_dims(warp_size, nwarps, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

            const auto launch = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, launch_params,
                    vx, vy, ids, (const float *) fusion.x_bias, (float *) dst, (uint32_t) ncols_x, (uint32_t) nrows_dst, nchannels_y_fd,
                    (uint32_t) stride_row_x, channel_ratio_fd, (uint32_t) stride_channel_x,
                    (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst, sample_ratio_fd,
                    (uint32_t) stride_sample_x, (uint32_t) stride_sample_y, (uint32_t) stride_sample_dst);
            };
            if constexpr (type == GGML_TYPE_MXFP4) {
                const int load = mmvq_volta_mxfp4_load();
                if (rows_per_warp % 2 == 0 && blocks_per_row_x % blocks_per_iter_1warp == blocks_per_iter_1warp/2 && mmvq_volta_mxfp4_tail()) {
                    switch (10*load + rows_per_warp) {
                        case  2: launch(mul_mat_vec_q_volta<type, 2, 0, true>); break;
                        case  4: launch(mul_mat_vec_q_volta<type, 4, 0, true>); break;
                        case 12: launch(mul_mat_vec_q_volta<type, 2, 1, true>); break;
                        case 14: launch(mul_mat_vec_q_volta<type, 4, 1, true>); break;
                        case 22: launch(mul_mat_vec_q_volta<type, 2, 2, true>); break;
                        case 24: launch(mul_mat_vec_q_volta<type, 4, 2, true>); break;
                        case 32: launch(mul_mat_vec_q_volta<type, 2, 3, true>); break;
                        case 34: launch(mul_mat_vec_q_volta<type, 4, 3, true>); break;
                        default: GGML_ABORT("fatal error");
                    }
                    return;
                }
                if (load > 0) {
                    switch (10*load + rows_per_warp) {
                        case 11: launch(mul_mat_vec_q_volta<type, 1, 1>); break;
                        case 12: launch(mul_mat_vec_q_volta<type, 2, 1>); break;
                        case 14: launch(mul_mat_vec_q_volta<type, 4, 1>); break;
                        case 21: launch(mul_mat_vec_q_volta<type, 1, 2>); break;
                        case 22: launch(mul_mat_vec_q_volta<type, 2, 2>); break;
                        case 24: launch(mul_mat_vec_q_volta<type, 4, 2>); break;
                        case 31: launch(mul_mat_vec_q_volta<type, 1, 3>); break;
                        case 32: launch(mul_mat_vec_q_volta<type, 2, 3>); break;
                        case 34: launch(mul_mat_vec_q_volta<type, 4, 3>); break;
                        default: GGML_ABORT("fatal error");
                    }
                    return;
                }
            }
            switch (rows_per_warp) {
                case 1: launch(mul_mat_vec_q_volta<type, 1>); break;
                case 2: launch(mul_mat_vec_q_volta<type, 2>); break;
                case 4: launch(mul_mat_vec_q_volta<type, 4>); break;
                default: GGML_ABORT("fatal error");
            }
            return;
        }
    }

    if constexpr (type == GGML_TYPE_Q8_0) {
        if (!has_ids && ncols_dst > 1 && type_dst == GGML_TYPE_F32 && nchannels_dst == 1 && nsamples_dst == 1 && GGML_CUDA_CC_IS_NVIDIA(cc)) {
            const int rows = mmvq_volta_q8_0_cols_rows(ncols_dst, cc >= GGML_CUDA_CC_VOLTA && cc < GGML_CUDA_CC_TURING);
            if (rows > 0) {
                GGML_ASSERT(!fusion.x_bias && !fusion.gate);
                const auto kernel = rows == 1 ? mmvq_q8_0_cols_kernel<1>(ncols_dst) : rows == 2 ? mmvq_q8_0_cols_kernel<2>(ncols_dst) : mmvq_q8_0_cols_kernel<4>(ncols_dst);
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                    dim3((nrows_dst + rows - 1)/rows, 1, 1), dim3(warp_size, calc_nwarps(type, 1, table_id), 1), 0, stream);
                ggml_cuda_kernel_launch(kernel, launch_params, vx, vy, (float *) dst, (uint32_t) ncols_x, (uint32_t) nrows_dst,
                    (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst);
                return;
            }
        }
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && (c_promoted || (c_small_k && mmvq_qp_warps(type, c_ncols_dst, MMVQ_PARAMETERS_GENERIC)));

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (qp_warps && blocks_per_row_x <= 2*blocks_per_iter_1warp) {
                launch(std::true_type{},  std::true_type{});
            } else if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            static constexpr int c_ncols_dst = 2;
            if constexpr (mmvq_qp_warps(type, c_ncols_dst, MMVQ_PARAMETERS_GENERIC)) {
                const auto launch = [&](auto halve_iters_tag) {
                    constexpr bool c_halve_iters = decltype(halve_iters_tag)::value;
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true, c_halve_iters);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true, c_halve_iters>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd,
                         stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                         sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                         dims.first, dims.second, 0, ids_stride, stream);
                };
                if (qp_warps && blocks_per_row_x <= 2*blocks_per_iter_1warp) {
                    if (blocks_per_row_x <= blocks_per_iter_1warp) {
                        launch(std::true_type{});
                    } else {
                        launch(std::false_type{});
                    }
                    break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_P:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_P>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_P:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_P>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
