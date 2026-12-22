#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmid.cuh"
#include "mmq-fp16.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <mma.h>

// A CUDA block multiplies NTILE rows of one expert with up to ROWS columns. It walks K in steps of KTILE: the weights of a step are
// converted once to FP16 in shared memory and used for all columns. The data of the next step is loaded into registers before the
// current one is multiplied, so the latency of the memory overlaps with the tensor cores.

static constexpr int NTILE = 128;

template <int rows_, int ktile_, int ksplit_, int rowsplit_, int min_blocks_>
struct mmq_fp16_config {
    static constexpr int rows       = rows_;
    static constexpr int ktile      = ktile_;
    static constexpr int ksplit     = ksplit_;                     // warps that share the K of a step
    static constexpr int rowsplit   = rowsplit_;                   // warps that share the columns
    static constexpr int min_blocks = min_blocks_;                 // CUDA blocks per SM that the registers have to allow
    static constexpr int nthreads   = NTILE*ksplit*rowsplit;       // a warp has 32 of the NTILE rows
    static constexpr int ntiles     = rows/8/rowsplit;             // tiles of 8 columns per warp
    static constexpr int ld         = ktile + 8;                   // the padding avoids bank conflicts
    static constexpr int nblocks    = NTILE*ktile/QK_MXFP4;        // MXFP4 blocks per step
    static constexpr int nw         = nblocks/nthreads;            // per thread
    static constexpr int nx4        = rows*ktile/8;                // 16 byte pieces of src1 per step
    static constexpr int nx         = (nx4 + nthreads - 1)/nthreads;
    static constexpr size_t nbytes_shared = size_t(NTILE + rows)*ld*sizeof(half);
    static_assert(nblocks % nthreads == 0, "bad number of threads");
    static_assert(size_t(ksplit*rowsplit*8*NTILE)*sizeof(float) <= size_t(NTILE*ld)*sizeof(half), "the results do not fit");
};

// index 0: up to 16 columns, index 1: up to 32
template <int ktile, int i> struct mmq_fp16_config_of;
template <> struct mmq_fp16_config_of<128, 0> { typedef mmq_fp16_config<16, 128, 2, 1, 2> type; };
template <> struct mmq_fp16_config_of<128, 1> { typedef mmq_fp16_config<32, 128, 1, 2, 2> type; };
template <> struct mmq_fp16_config_of< 64, 0> { typedef mmq_fp16_config<16,  64, 1, 1, 4> type; };
template <> struct mmq_fp16_config_of< 64, 1> { typedef mmq_fp16_config<32,  64, 1, 1, 4> type; };
template <> struct mmq_fp16_config_of< 32, 0> { typedef mmq_fp16_config<16,  32, 1, 1, 8> type; };
template <> struct mmq_fp16_config_of< 32, 1> { typedef mmq_fp16_config<32,  32, 1, 1, 7> type; };

// The 17 bytes of a block are in 2 aligned pieces of 16 bytes, both have at least one of its bytes.
struct mxfp4_raw {
    uint4 lo, hi;
};

static __device__ __forceinline__ void mxfp4_store_fp16(const mxfp4_raw & raw, const uint32_t offset, half * dst) {
    // move the block to the start of v: v[0..4] = exponent and 16 bytes of data
    uint32_t v[8] = { raw.lo.x, raw.lo.y, raw.lo.z, raw.lo.w, raw.hi.x, raw.hi.y, raw.hi.z, raw.hi.w };
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        v[i] = offset & 8 ? v[i + 2] : v[i];
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        v[i] = offset & 4 ? v[i + 1] : v[i];
    }
    const uint32_t sh = 8*(offset & 3);
    const int      e  = int((v[0] >> sh) & 0xFF) - 127;

    // The low byte of the FP16 values 0, 0.5, 1, 1.5, 2, 3, 4, 6 is 0. The table has the high bytes with the exponent of the block added.
    // Exponents below -13 would need subnormal values: these weights are below 4e-4 and become 0.
    const int      e4 = 4*min(e, 13);
    const bool     ok = e >= -13;
    const uint32_t t0 = ok ? 0x3E3C3800u + uint32_t(e4)*0x01010100u : 0;
    const uint32_t t1 = ok ? 0x46444240u + uint32_t(e4)*0x01010101u : 0;
    const uint32_t t2 = t0 | 0x80808080u;
    const uint32_t t3 = t1 | 0x80808080u;

    uint32_t low[8], high[8]; // pairs of FP16 values from the low and from the high nibbles
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // the data starts one byte after the exponent
        const uint32_t q   = __funnelshift_r(__funnelshift_r(v[i], v[i + 1], sh), __funnelshift_r(v[i + 1], v[i + 2], sh), 8);
        const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t pos = __byte_perm(t0, t1, q >> 16*h);
            const uint32_t neg = __byte_perm(t2, t3, q >> 16*h);
            const uint32_t b   = __byte_perm(pos, neg, sel >> 16*h);
            low [2*i + h] = __byte_perm(b, 0, 0x2404);
            high[2*i + h] = __byte_perm(b, 0, 0x3414);
        }
    }
    uint4 * d = (uint4 *) dst;
    d[0] = make_uint4(low [0], low [1], low [2], low [3]);
    d[1] = make_uint4(low [4], low [5], low [6], low [7]);
    d[2] = make_uint4(high[0], high[1], high[2], high[3]);
    d[3] = make_uint4(high[4], high[5], high[6], high[7]);
}

// tile_spec: tiles with up to C::rows columns, ids_src1/ids_dst: row of src1/dst for each column
template <typename C>
__launch_bounds__(C::nthreads, C::min_blocks)
static __global__ void mul_mat_id_mxfp4_fp16(
        const char * __restrict__ x, const half * __restrict__ y, const float * __restrict__ y_scale,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst, const int ne00, const int64_t nb01, const int64_t nb02, const int64_t stride_dst) {
    using namespace nvcuda;

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int ncols = ts.col_high - ts.col_low;
    if (ncols == 0) {
        return;
    }

    extern __shared__ __align__(16) char data_mmq_fp16[];
    half * ws = (half *) data_mmq_fp16;
    half * ys = ws + NTILE*C::ld;

    const int tid    = threadIdx.x;
    const int slice  = (tid/32) % 4;
    const int khalf  = (tid/NTILE) % C::ksplit;
    const int rgroup = (tid/NTILE) / C::ksplit;
    const int row0   = blockIdx.x*NTILE;
    const int ntiles = (ncols + 7)/8;

    const char * x0 = x + ts.expert*nb02 + row0*nb01;

    mxfp4_raw next_x[C::nw];
    uint4     next_y[C::nx];
    const half * y_row[C::nx];
#pragma unroll
    for (int i = 0; i < C::nx; ++i) {
        const int r = (i*C::nthreads + tid)/(C::ktile/8);
        y_row[i] = r < ncols ? y + int64_t(ids_src1[ts.col_low + r])*ne00 : nullptr;
    }

    const auto x_block = [&](const int i, const int k0) {
        const int l = i*C::nthreads + tid;
        constexpr int per_row = C::ktile/QK_MXFP4;
        return (uintptr_t) (x0 + (l/per_row)*nb01 + (k0/QK_MXFP4 + l % per_row)*sizeof(block_mxfp4));
    };
    const auto load = [&](const int k0) {
#pragma unroll
        for (int i = 0; i < C::nw; ++i) {
            const uint4 * a = (const uint4 *) (x_block(i, k0) & ~(uintptr_t) 15);
            next_x[i].lo = __ldg(a);
            next_x[i].hi = __ldg(a + 1);
        }
#pragma unroll
        for (int i = 0; i < C::nx; ++i) {
            const int c = (i*C::nthreads + tid) % (C::ktile/8);
            next_y[i] = y_row[i] != nullptr ? __ldg((const uint4 *) (y_row[i] + k0) + c) : make_uint4(0, 0, 0, 0);
        }
    };

    wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc[C::ntiles];
#pragma unroll
    for (int t = 0; t < C::ntiles; ++t) {
        wmma::fill_fragment(acc[t], 0.0f);
    }

    load(0);
    for (int k0 = 0; k0 < ne00; k0 += C::ktile) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < C::nw; ++i) {
            const int l = i*C::nthreads + tid;
            constexpr int per_row = C::ktile/QK_MXFP4;
            mxfp4_store_fp16(next_x[i], x_block(i, k0) & 15, ws + (l/per_row)*C::ld + (l % per_row)*QK_MXFP4);
        }
#pragma unroll
        for (int i = 0; i < C::nx; ++i) {
            const int l = i*C::nthreads + tid;
            if (l < C::nx4) {
                ((uint4 *) (ys + (l/(C::ktile/8))*C::ld))[l % (C::ktile/8)] = next_y[i];
            }
        }
        if (k0 + C::ktile < ne00) {
            load(k0 + C::ktile);
        }
        __syncthreads();

#pragma unroll
        for (int k1 = 0; k1 < C::ktile/C::ksplit; k1 += 16) {
            const int k = khalf*(C::ktile/C::ksplit) + k1;
            wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(b, ws + slice*32*C::ld + k, C::ld);
#pragma unroll
            for (int t = 0; t < C::ntiles; ++t) {
                const int tile = rgroup*C::ntiles + t;
                if (tile < ntiles) {
                    wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, ys + tile*8*C::ld + k, C::ld);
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
        if (rgroup*C::ntiles + t < ntiles) {
            wmma::store_matrix_sync(res + (rgroup*C::ksplit + khalf)*8*NTILE + slice*32, acc[t], NTILE, wmma::mem_row_major);
        }
        __syncthreads();
        for (int l = tid; l < C::rowsplit*8*NTILE; l += C::nthreads) {
            const int rg  = l/(8*NTILE);
            const int c   = (l/NTILE) % 8;
            const int col = (rg*C::ntiles + t)*8 + c;
            if (col < ncols) {
                const int pos = c*NTILE + l % NTILE;
                float v = res[rg*C::ksplit*8*NTILE + pos];
#pragma unroll
                for (int h = 1; h < C::ksplit; ++h) {
                    v += res[(rg*C::ksplit + h)*8*NTILE + pos];
                }
                dst[ids_dst[ts.col_low + col]*stride_dst + row0 + l % NTILE] = v*y_scale[ids_src1[ts.col_low + col]];
            }
        }
    }
}

static constexpr int MMQ_FP16_Y_NTHREADS = 256;
static constexpr int MMQ_FP16_Y_NVAL     = 16; // values per thread

// Rows of src1 to FP16. A power of 2 brings the largest value of each row to [1, 2), so FP16 cannot overflow and the scaling is exact.
__launch_bounds__(MMQ_FP16_Y_NTHREADS)
static __global__ void mmq_fp16_convert_y(
        const char * __restrict__ src, half * __restrict__ dst, float * __restrict__ scale, const int ne0, const int ne1, const size_t nb1, const size_t nb2) {
    __shared__ float warp_max[MMQ_FP16_Y_NTHREADS/32];

    const int   row = blockIdx.y*ne1 + blockIdx.x;
    const float4 * s = (const float4 *) (src + blockIdx.y*nb2 + blockIdx.x*nb1);

    float4 v[MMQ_FP16_Y_NVAL/4];
    float  m = 0.0f;
#pragma unroll
    for (int i = 0; i < MMQ_FP16_Y_NVAL/4; ++i) {
        const int l = i*MMQ_FP16_Y_NTHREADS + threadIdx.x;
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
    for (int w = 0; w < MMQ_FP16_Y_NTHREADS/32; ++w) {
        m = fmaxf(m, warp_max[w]);
    }

    // 2^floor(log2(m)), limited so that its inverse is also a normal number
    const int   e   = m > 0.0f ? min(max(int((__float_as_uint(m) >> 23) & 0xFF), 1), 253) : 127;
    const float inv = __uint_as_float(uint32_t(254 - e) << 23);
    if (threadIdx.x == 0) {
        scale[row] = __uint_as_float(uint32_t(e) << 23);
    }
    half2 * d = (half2 *) (dst + int64_t(row)*ne0);
#pragma unroll
    for (int i = 0; i < MMQ_FP16_Y_NVAL/4; ++i) {
        const int l = i*MMQ_FP16_Y_NTHREADS + threadIdx.x;
        if (l < ne0/4) {
            d[2*l + 0] = __float22half2_rn(make_float2(v[i].x*inv, v[i].y*inv));
            d[2*l + 1] = __float22half2_rn(make_float2(v[i].z*inv, v[i].w*inv));
        }
    }
}

// GGML_CUDA_VOLTA_MMQ_FP16: K step 32, 64 or 128, 0 disables the kernel (default). A negative value uses it on all NVIDIA GPUs, for tests.
static int mmq_fp16_env() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_VOLTA_MMQ_FP16");
        const int v = env != nullptr ? atoi(env) : 0;
        if (v != 0 && std::abs(v) != 32 && std::abs(v) != 64 && std::abs(v) != 128) {
            GGML_LOG_WARN("%s: GGML_CUDA_VOLTA_MMQ_FP16 must be 0, 32, 64 or 128, using 0\n", __func__);
            return 0;
        }
        return v;
    }();
    return value;
}

bool ggml_cuda_should_use_mmq_fp16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    const int env = mmq_fp16_env();
    if (env == 0 || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_VOLTA || (env > 0 && cc >= GGML_CUDA_CC_TURING)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    return src0->type == GGML_TYPE_MXFP4 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
        K % 128 == 0 && K <= MMQ_FP16_Y_NTHREADS*MMQ_FP16_Y_NVAL && src0->ne[1] % NTILE == 0 && src0->ne[3] == 1 &&
        src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src1->ne[1]*src1->ne[2] <= 65535*(int64_t) 16 && src1->ne[2] <= 65535 &&
        (uintptr_t) src1->data % 16 == 0 && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && dst->nb[2] == dst->ne[1]*dst->nb[1] &&
        ids->ne[1] > 32 && ids->ne[0]*ids->ne[1] > 2*src0->ne[2]; // MMVQ and MMQ are for few columns per expert
}

template <typename C>
static void launch_mul_mat_id_mxfp4_fp16(
        const ggml_tensor * src0, const half * y, const float * y_scale, const int32_t * ids_src1, const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int n_tiles, ggml_tensor * dst, cudaStream_t stream) {
    if (n_tiles == 0) {
        return;
    }
    const dim3 block_nums(src0->ne[1]/NTILE, n_tiles, 1);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_id_mxfp4_fp16<C>, C::nbytes_shared);
    mul_mat_id_mxfp4_fp16<C><<<block_nums, C::nthreads, C::nbytes_shared, stream>>>(
        (const char *) src0->data, y, y_scale, ids_src1, ids_dst, tile_spec, (float *) dst->data,
        src0->ne[0], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_id_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();

    const int64_t n_experts   = src0->ne[2];
    const int64_t n_used      = ids->ne[0];
    const int64_t n_tokens    = ids->ne[1];
    const int64_t ne_get_rows = n_used*n_tokens;
    const int64_t nrows_y     = src1->ne[1]*src1->ne[2];

    ggml_cuda_pool_alloc<half>  y(ctx.pool(), nrows_y*src1->ne[0]);
    ggml_cuda_pool_alloc<float> y_scale(ctx.pool(), nrows_y);
    mmq_fp16_convert_y<<<dim3(src1->ne[1], src1->ne[2], 1), MMQ_FP16_Y_NTHREADS, 0, stream>>>(
        (const char *) src1->data, y.get(), y_scale.get(), src1->ne[0], src1->ne[1], src1->nb[1], src1->nb[2]);
    CUDA_CHECK(cudaGetLastError());

    // one tile per expert, then tiles of up to 16 and 32 columns
    ggml_cuda_mm_ids_widths widths;
    widths.add(16, n_experts, ne_get_rows);
    widths.add(32, n_experts, ne_get_rows);

    const int n_tiles_experts = ggml_cuda_mm_ids_n_tiles(n_experts, ne_get_rows, ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst (ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> counts  (ctx.pool(), widths.n);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles_experts(ctx.pool(), n_tiles_experts);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles        (ctx.pool(), widths.n_tiles());

    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tiles_experts.get(),
        n_experts, n_tokens, n_used, /*nchannels_y =*/ src1->ne[1], /*tile_width =*/ ne_get_rows, ids->nb[1]/sizeof(int32_t),
        /*sis1 =*/ src1->ne[1], /*write_inverse =*/ false, dst->data, dst->ne[0], dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), dst->type, stream);
    ggml_cuda_launch_mm_ids_split(tiles_experts.get(), n_tiles_experts, widths, tiles.get(), counts.get(), stream);
    CUDA_CHECK(cudaGetLastError());

    const auto launch = [&](auto config, const int i) {
        launch_mul_mat_id_mxfp4_fp16<decltype(config)>(src0, y.get(), y_scale.get(), ids_src1.get(), ids_dst.get(),
            tiles.get() + widths.offset[i], widths.size[i], dst, stream);
    };
    // the wide tiles take longer, so they go first
    switch (std::abs(mmq_fp16_env())) {
        case  32:
            launch(mmq_fp16_config_of< 32, 1>::type(), 1);
            launch(mmq_fp16_config_of< 32, 0>::type(), 0);
            break;
        case  64:
            launch(mmq_fp16_config_of< 64, 1>::type(), 1);
            launch(mmq_fp16_config_of< 64, 0>::type(), 0);
            break;
        case 128:
            launch(mmq_fp16_config_of<128, 1>::type(), 1);
            launch(mmq_fp16_config_of<128, 0>::type(), 0);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#else

bool ggml_cuda_should_use_mmq_fp16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
}

void ggml_cuda_mul_mat_id_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    GGML_ABORT("fatal error");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
