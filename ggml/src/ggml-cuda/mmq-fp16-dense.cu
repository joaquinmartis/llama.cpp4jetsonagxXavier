#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-fp16.cuh"
#include "mmvq.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <mma.h>

// A CUDA block multiplies NROWS rows of src0 with up to COLS columns of src1. It walks K in steps of KTILE: the weights of a step are
// converted to FP16 in shared memory once for all columns. cuBLAS needs all weights in FP16 in a buffer before the GEMM, and the results
// in FP16 have to be converted after it. The data of the next step is loaded before the current one is multiplied.

static constexpr int NROWS = 128;
static constexpr int KTILE = 64;
static constexpr int LD    = KTILE + 8; // the padding avoids bank conflicts

template <int COLS, int SPLIT> // SPLIT: groups of 4 warps that share the columns
struct mmq_fp16_dense_config {
    static constexpr int cols     = COLS;
    static constexpr int split    = SPLIT;
    static constexpr int nthreads = NROWS*SPLIT;
    static constexpr int ntiles   = COLS/8/SPLIT;                           // tiles of 8 columns per warp
    static constexpr int nblocks  = NROWS*KTILE/QK8_0;                      // Q8_0 blocks per step
    static constexpr int nw       = (nblocks + nthreads - 1)/nthreads;      // per thread
    static constexpr int nx4      = COLS*KTILE/8;                           // 16 byte pieces of src1 per step
    static constexpr int nx       = (nx4 + nthreads - 1)/nthreads;          // per thread
    static constexpr size_t nbytes_shared = size_t(NROWS + COLS)*LD*sizeof(half);
    static_assert(size_t(SPLIT*8*NROWS)*sizeof(float) <= size_t(NROWS*LD)*sizeof(half), "the results do not fit");
};

// the 34 bytes of a block are in 3 aligned pieces of 16 bytes
struct q8_0_raw {
    uint4 v[3];
};

static __device__ __forceinline__ void q8_0_store_fp16(const q8_0_raw & raw, const uint32_t offset, half * dst) {
    // move the block to the start of v
    uint32_t v[12] = {
        raw.v[0].x, raw.v[0].y, raw.v[0].z, raw.v[0].w, raw.v[1].x, raw.v[1].y, raw.v[1].z, raw.v[1].w,
        raw.v[2].x, raw.v[2].y, raw.v[2].z, raw.v[2].w };
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        v[i] = offset & 8 ? v[i + 2] : v[i];
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        v[i] = offset & 4 ? v[i + 1] : v[i];
    }
    // the offset is even: d is in the low or in the high half of v[0], and the data follows
    const bool     odd = offset & 2;
    const uint32_t d16 = odd ? v[0] >> 16 : v[0] & 0xFFFF;
    const float    d   = __half2float(__ushort_as_half((unsigned short) d16));

    half2 * h = (half2 *) dst;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t q = odd ? v[i + 1] : __funnelshift_r(v[i], v[i + 1], 16);
        // same values as dequantize_row_q8_0 to FP16
        h[2*i + 0] = __float22half2_rn(make_float2(d*float(int8_t(q      )), d*float(int8_t(q >>  8))));
        h[2*i + 1] = __float22half2_rn(make_float2(d*float(int8_t(q >> 16)), d*float(int8_t(q >> 24))));
    }
}

template <typename C>
__launch_bounds__(C::nthreads, C::split >= 4 ? 1 : 2)
static __global__ void mul_mat_q8_0_fp16(
        const char * __restrict__ x, const half * __restrict__ y, const float * __restrict__ y_scale, float * __restrict__ dst,
        const int ne00, const int ne01, const int ne11, const int64_t nb01, const int64_t stride_dst) {
    using namespace nvcuda;

    extern __shared__ __align__(16) char data_mmq_fp16_dense[];
    half * ws = (half *) data_mmq_fp16_dense;
    half * ys = ws + NROWS*LD;

    const int tid    = threadIdx.x;
    const int slice  = (tid/32) % 4;
    const int group  = tid/NROWS;
    const int row0   = blockIdx.x*NROWS;
    const int col0   = blockIdx.y*C::cols;
    const int nrows  = min(NROWS, ne01 - row0);
    const int ncols  = min(C::cols, ne11 - col0);
    const int ntiles = (ncols + 7)/8;

    q8_0_raw next_x[C::nw];
    uint4    next_y[C::nx];

    const auto x_block = [&](const int l, const int k0) {
        constexpr int per_row = KTILE/QK8_0;
        return (uintptr_t) (x + (row0 + l/per_row)*nb01 + (k0/QK8_0 + l % per_row)*sizeof(block_q8_0));
    };
    const auto x_used = [&](const int l) {
        return l < C::nblocks && l/(KTILE/QK8_0) < nrows;
    };
    const auto load = [&](const int k0) {
#pragma unroll
        for (int i = 0; i < C::nw; ++i) {
            const int l = i*C::nthreads + tid;
            if (x_used(l)) {
                const uint4 * a = (const uint4 *) (x_block(l, k0) & ~(uintptr_t) 15);
                next_x[i].v[0] = __ldg(a);
                next_x[i].v[1] = __ldg(a + 1);
                next_x[i].v[2] = __ldg(a + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < C::nx; ++i) {
            const int l = i*C::nthreads + tid;
            const int r = l/(KTILE/8);
            next_y[i] = r < ncols ? __ldg((const uint4 *) (y + int64_t(col0 + r)*ne00 + k0) + l % (KTILE/8)) : make_uint4(0, 0, 0, 0);
        }
    };

    // rows that do not exist
    for (int l = tid; l < NROWS*KTILE/8; l += C::nthreads) {
        ((uint4 *) (ws + (l/(KTILE/8))*LD))[l % (KTILE/8)] = make_uint4(0, 0, 0, 0);
    }

    wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc[C::ntiles];
#pragma unroll
    for (int t = 0; t < C::ntiles; ++t) {
        wmma::fill_fragment(acc[t], 0.0f);
    }

    load(0);
    for (int k0 = 0; k0 < ne00; k0 += KTILE) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < C::nw; ++i) {
            const int l = i*C::nthreads + tid;
            if (x_used(l)) {
                constexpr int per_row = KTILE/QK8_0;
                q8_0_store_fp16(next_x[i], x_block(l, k0) & 15, ws + (l/per_row)*LD + (l % per_row)*QK8_0);
            }
        }
#pragma unroll
        for (int i = 0; i < C::nx; ++i) {
            const int l = i*C::nthreads + tid;
            if (l < C::nx4) {
                ((uint4 *) (ys + (l/(KTILE/8))*LD))[l % (KTILE/8)] = next_y[i];
            }
        }
        if (k0 + KTILE < ne00) {
            load(k0 + KTILE);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < KTILE; k += 16) {
            wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(b, ws + slice*32*LD + k, LD);
#pragma unroll
            for (int t = 0; t < C::ntiles; ++t) {
                const int tile = group*C::ntiles + t;
                if (tile < ntiles) {
                    wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, ys + tile*8*LD + k, LD);
                    wmma::mma_sync(acc[t], a, b, acc[t]);
                }
            }
        }
    }

    // The results of 8 columns go through the shared memory of the weights, because the layout of the fragments is unspecified.
    float * res = (float *) ws;
#pragma unroll
    for (int t = 0; t < C::ntiles; ++t) {
        __syncthreads();
        const int tile = group*C::ntiles + t;
        if (tile < ntiles) {
            wmma::store_matrix_sync(res + group*8*NROWS + slice*32, acc[t], NROWS, wmma::mem_row_major);
        }
        __syncthreads();
        const int row = tid % NROWS;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int col = tile*8 + c;
            if (col < ncols && row < nrows) {
                dst[(col0 + col)*stride_dst + row0 + row] = res[(group*8 + c)*NROWS + row]*y_scale[col0 + col];
            }
        }
    }
}

static constexpr int CONVERT_NTHREADS = 256;

// Rows of src1 to FP16. A power of 2 brings the largest value of each row to [1, 2), so FP16 cannot overflow and the scaling is exact.
template <int NVAL> // values per thread
__launch_bounds__(CONVERT_NTHREADS)
static __global__ void mmq_fp16_dense_convert_y(
        const char * __restrict__ src, half * __restrict__ dst, float * __restrict__ scale, const int ne0, const size_t nb1) {
    __shared__ float warp_max[CONVERT_NTHREADS/32];

    const int      row = blockIdx.x;
    const float4 * s   = (const float4 *) (src + row*nb1);

    float4 v[NVAL/4];
    float  m = 0.0f;
#pragma unroll
    for (int i = 0; i < NVAL/4; ++i) {
        const int l = i*CONVERT_NTHREADS + threadIdx.x;
        v[i] = l < ne0/4 ? s[l] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) {
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFF, m, d, 32));
    }
    if (threadIdx.x % 32 == 0) {
        warp_max[threadIdx.x/32] = m;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < CONVERT_NTHREADS/32; ++w) {
        m = fmaxf(m, warp_max[w]);
    }

    // 2^floor(log2(m)), limited so that its inverse is also a normal number
    const int   e   = m > 0.0f ? min(max(int((__float_as_uint(m) >> 23) & 0xFF), 1), 253) : 127;
    const float inv = __uint_as_float(uint32_t(254 - e) << 23);
    if (threadIdx.x == 0) {
        scale[row] = __uint_as_float(uint32_t(e) << 23);
    }
    uint2 * d = (uint2 *) (dst + int64_t(row)*ne0);
#pragma unroll
    for (int i = 0; i < NVAL/4; ++i) {
        const int l = i*CONVERT_NTHREADS + threadIdx.x;
        if (l < ne0/4) {
            const half2 a = __float22half2_rn(make_float2(v[i].x*inv, v[i].y*inv));
            const half2 b = __float22half2_rn(make_float2(v[i].z*inv, v[i].w*inv));
            d[l] = make_uint2(*(const uint32_t *) &a, *(const uint32_t *) &b);
        }
    }
}

typedef void (*mmq_fp16_dense_launch_t)(const ggml_tensor * src0, const half * y, const float * y_scale, ggml_tensor * dst, cudaStream_t stream);

template <typename C>
static void launch_mul_mat_q8_0_fp16(const ggml_tensor * src0, const half * y, const float * y_scale, ggml_tensor * dst, cudaStream_t stream) {
    const int ne01 = src0->ne[1];
    const int ne11 = dst->ne[1];
    // the blocks with the same columns run at the same time, so that they share src1 in the L2 cache
    const dim3 block_nums((ne01 + NROWS - 1)/NROWS, (ne11 + C::cols - 1)/C::cols, 1);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q8_0_fp16<C>, C::nbytes_shared);
    mul_mat_q8_0_fp16<C><<<block_nums, C::nthreads, C::nbytes_shared, stream>>>(
        (const char *) src0->data, y, y_scale, (float *) dst->data, src0->ne[0], ne01, ne11, src0->nb[1], dst->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

static mmq_fp16_dense_launch_t mmq_fp16_dense_kernel(const int cols, const int split) {
    switch (cols*10 + split) {
        case  641: return launch_mul_mat_q8_0_fp16<mmq_fp16_dense_config< 64, 1>>;
        case 1281: return launch_mul_mat_q8_0_fp16<mmq_fp16_dense_config<128, 1>>;
        case 1282: return launch_mul_mat_q8_0_fp16<mmq_fp16_dense_config<128, 2>>;
        case 2564: return launch_mul_mat_q8_0_fp16<mmq_fp16_dense_config<256, 4>>;
        default:   return nullptr;
    }
}

struct mmq_fp16_dense_choice {
    mmq_fp16_dense_launch_t launch = nullptr;
    bool mmvq = false; // MMVQ for groups of 8 columns
};

// GGML_CUDA_VOLTA_Q8_0_FP16: columns[:split] of the tiles, 0 = cuBLAS (default), optionally followed by other tiles for some shapes
// (rows x K of the weights), for example 256,72x3072:64,3072x4096:0. The tiles are 64, 128 (split 1 or 2) and 256.
// GGML_CUDA_VOLTA_Q8_0_FP16_FEW=N/list: another list for up to N columns, for example 160/128,3072x768:64. The time cuBLAS needs to
// convert the weights does not depend on the columns, so the kernel can be faster for a short prompt even if it is not for 512 tokens.
// In this list 8 is MMVQ for groups of 8 columns.
// A minus sign at the start of a list uses the kernels on all NVIDIA GPUs, for tests.
// Both are read for each operation, so that test-backend-ops can compare values without loading the weights again.
static mmq_fp16_dense_choice mmq_fp16_dense_get(const ggml_tensor * src0, const int64_t ncols, const int cc) {
    const char * name = "GGML_CUDA_VOLTA_Q8_0_FP16_FEW";
    const char * s    = getenv(name);
    bool few = false;
    bool ok  = true;
    if (s != nullptr && *s != '\0' && strcmp(s, "0") != 0) {
        int max = 0, n = 0;
        ok  = sscanf(s, "%d/%n", &max, &n) == 1 && n > 0;
        few = !ok || ncols <= max;
        s  += n;
    }
    if (!few) {
        name = "GGML_CUDA_VOLTA_Q8_0_FP16";
        s    = getenv(name);
    }
    if (s == nullptr || *s == '\0' || strcmp(s, "0") == 0) {
        return {};
    }
    const bool any = *s == '-';
    s += any;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_VOLTA || (!any && cc >= GGML_CUDA_CC_TURING)) {
        return {};
    }
    mmq_fp16_dense_choice result;
    for (bool first = true; ok; first = false) {
        long long m = 0, k = 0;
        int cols = 0, split = 0, n = 0;
        if (!first) {
            ok = sscanf(s, "%lldx%lld:%n", &m, &k, &n) == 2 && n > 0;
            s += n;
        }
        n = 0;
        ok = ok && sscanf(s, "%d%n", &cols, &n) == 1;
        s += n;
        if (ok && *s == ':') {
            n = 0;
            ok = sscanf(s, ":%d%n", &split, &n) == 1;
            s += n;
        } else {
            split = cols == 256 ? 4 : cols == 128 ? 2 : 1;
        }
        mmq_fp16_dense_choice c;
        c.launch = mmq_fp16_dense_kernel(cols, split);
        c.mmvq   = few && cols == 8;
        ok = ok && (cols == 0 || c.mmvq || c.launch != nullptr);
        if (ok && (first || (m == src0->ne[1] && k == src0->ne[0]))) {
            result = c;
        }
        if (!ok || *s == '\0') {
            break;
        }
        ok = *s++ == ',';
    }
    if (!ok) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: bad value of %s, using cuBLAS\n", __func__, name);
            warned = true;
        }
        return {};
    }
    return result;
}

static constexpr int64_t MMQ_FP16_DENSE_MAX_K = 48*CONVERT_NTHREADS;

bool ggml_cuda_should_use_mmq_fp16_dense(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const mmq_fp16_dense_choice choice = mmq_fp16_dense_get(src0, src1->ne[1], cc);
    if (choice.launch == nullptr && !choice.mmvq) {
        return false;
    }
    return src0->ne[0] % KTILE == 0 && src0->ne[0] <= MMQ_FP16_DENSE_MAX_K && src0->nb[0] == ggml_type_size(src0->type) &&
        ggml_nrows(src0) == src0->ne[1] && ggml_nrows(src1) == src1->ne[1] && (uintptr_t) src0->data % 2 == 0 && src0->nb[1] % 2 == 0 &&
        src1->nb[0] == sizeof(float) && (uintptr_t) src1->data % 16 == 0 && src1->nb[1] % 16 == 0 && dst->nb[0] == sizeof(float) &&
        src0->ne[1] <= 65535*(int64_t) NROWS && src1->ne[1] <= 65535;
}

void ggml_cuda_mul_mat_fp16_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];

    const mmq_fp16_dense_choice choice = mmq_fp16_dense_get(src0, ne11, ggml_cuda_info().devices[ctx.device].cc);
    if (choice.mmvq) {
        for (int64_t col = 0; col < ne11; col += MMVQ_MAX_BATCH_SIZE) {
            ggml_tensor y = *src1;
            ggml_tensor d = *dst;
            for (ggml_tensor * t : { &y, &d }) {
                t->data  = (char *) t->data + col*t->nb[1];
                t->ne[1] = std::min<int64_t>(MMVQ_MAX_BATCH_SIZE, ne11 - col);
                t->nb[2] = t->ne[1]*t->nb[1];
                t->nb[3] = t->nb[2];
            }
            ggml_cuda_mul_mat_vec_q(ctx, src0, &y, nullptr, &d);
        }
        return;
    }

    ggml_cuda_pool_alloc<half>  y(ctx.pool(), ne10*ne11);
    ggml_cuda_pool_alloc<float> y_scale(ctx.pool(), ne11);
    const auto convert_y = ne10 <= 16*CONVERT_NTHREADS ? mmq_fp16_dense_convert_y<16> : mmq_fp16_dense_convert_y<48>;
    convert_y<<<ne11, CONVERT_NTHREADS, 0, stream>>>((const char *) src1->data, y.get(), y_scale.get(), ne10, src1->nb[1]);
    CUDA_CHECK(cudaGetLastError());

    choice.launch(src0, y.get(), y_scale.get(), dst, stream);
}

#else

bool ggml_cuda_should_use_mmq_fp16_dense(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
}

void ggml_cuda_mul_mat_fp16_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("fatal error");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
