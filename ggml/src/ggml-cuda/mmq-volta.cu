#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-float.cuh"
#include "mmq-volta.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <mma.h>

static constexpr int MMQ_VOLTA_NWARPS = 4;
static constexpr int MMQ_VOLTA_I      = 32*MMQ_VOLTA_NWARPS;
// 256 int8 values, 8 scales and padding against bank conflicts, in 32 bit elements
static constexpr int MMQ_VOLTA_STRIDE = ggml_cuda_mmq_get_sram_stride(GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1);

static constexpr size_t mmq_volta_nbytes_shared(const int J) {
    return sizeof(int)*(J + J*MMQ_TILE_Y_K + MMQ_VOLTA_I*MMQ_VOLTA_STRIDE);
}

// Loads the 16 bytes at p, which has no alignment, with two aligned loads.
// Both loads only touch 16 byte units that overlap with [p, p + 16).
static __device__ __forceinline__ void mmq_volta_load_16b(const uint8_t * p, uint32_t * q) {
    const uintptr_t a  = (uintptr_t) p;
    const uint4     lo = *(const uint4 *) ( a       & ~(uintptr_t) 15);
    const uint4     hi = *(const uint4 *) ((a + 15) & ~(uintptr_t) 15);

    uint32_t v[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        v[i] = a & 8 ? v[i + 2] : v[i];
    }
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        v[i] = a & 4 ? v[i + 1] : v[i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = __funnelshift_r(v[i], v[i + 1], 8*(a & 3));
    }
}

// One block multiplies MMQ_VOLTA_I rows of an expert with up to J columns. Unlike mul_mat_q it only works on the columns
// that the tile has: in groups of 8 with WMMA, or one by one with DP4A for tiles of up to ncols_dp4a columns.
// The integer sums and the order of the float operations are those of the DP4A kernel, so the results are the same.
template <int J>
__launch_bounds__(32*MMQ_VOLTA_NWARPS)
static __global__ void mul_mat_id_mxfp4_volta(
        const block_mxfp4 * __restrict__ x, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, float * __restrict__ dst,
        const int nblocks_x, const int64_t stride_row_x, const int64_t stride_channel_x, const int64_t ncols_y,
        const int64_t stride_col_dst, const int ncols_dp4a) {
#if __CUDA_ARCH__ >= 720
    using namespace nvcuda;

    const ggml_cuda_mm_id_tile_spec spec = tile_spec[blockIdx.x];
    const int ncols = spec.col_high - spec.col_low;
    if (ncols == 0) {
        return;
    }

    constexpr int I       = MMQ_VOLTA_I;
    constexpr int S       = MMQ_VOLTA_STRIDE;
    constexpr int blocks  = MMQ_ITER_K/QK_MXFP4; // per row and iteration
    constexpr int stride_y_block = sizeof(block_q8_1_mmq)/sizeof(int);
    static_assert(stride_y_block == MMQ_TILE_Y_K, "bad y tile size");

    extern __shared__ int data_mul_mat_id_volta[];
    int         * ids_shared = data_mul_mat_id_volta;
    int         * tile_y     = ids_shared + J;
    const float * tile_y_d   = (const float *) tile_y;
    int         * tile_x     = tile_y + J*MMQ_TILE_Y_K;
    float       * tile_x_d   = (float *) (tile_x + 2*MMQ_TILE_NE_K);

    const int tid  = threadIdx.y*32 + threadIdx.x;
    const int row0 = threadIdx.y*32; // first row of this warp

    for (int j = tid; j < ncols; j += I) {
        ids_shared[j] = ids_dst[spec.col_low + j];
    }

    // The position of the fragment elements in the matrix is unspecified, get it by loading a matrix of indices.
    for (int l = tid; l < 32*8; l += I) {
        tile_x[l] = l;
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 32, 8, 16, int32_t> pos;
    wmma::load_matrix_sync(pos, tile_x, 8, wmma::mem_row_major);
    __syncthreads();

    const bool use_dp4a = ncols <= ncols_dp4a;

    const int64_t row_dst = int64_t(blockIdx.y)*I;
    const block_mxfp4 * x0 = x + spec.expert*stride_channel_x + row_dst*stride_row_x;
    const int         * y0 = y + int64_t(spec.col_low)*stride_y_block;

    float sum[J] = {0.0f};

    for (int kb0 = 0; kb0 < nblocks_x; kb0 += blocks) {
        constexpr int rows = 32/blocks; // per warp and step
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += rows*MMQ_VOLTA_NWARPS) {
            const int i  = i0 + threadIdx.y*rows + threadIdx.x/blocks;
            const int ib = threadIdx.x % blocks;

            const block_mxfp4 * bx = x0 + i*stride_row_x + kb0 + ib;

            uint32_t q[4];
            mmq_volta_load_16b(bx->qs, q);
            const int2 v0 = get_int_from_table_16(q[0], kvalues_mxfp4);
            const int2 v1 = get_int_from_table_16(q[1], kvalues_mxfp4);
            const int2 v2 = get_int_from_table_16(q[2], kvalues_mxfp4);
            const int2 v3 = get_int_from_table_16(q[3], kvalues_mxfp4);

            int4 * row = (int4 *) (tile_x + i*S + ib*8);
            row[0] = make_int4(v0.x, v1.x, v2.x, v3.x);
            row[1] = make_int4(v0.y, v1.y, v2.y, v3.y);
            tile_x_d[i*S + ib] = ggml_cuda_e8m0_to_fp32(bx->e)*0.5f;
        }

#pragma unroll
        for (int m = 0; m < MMQ_ITER_K/QK8_1_MMQ; ++m) {
            const int4 * by = (const int4 *) (y0 + ncols_y*(kb0*QK_MXFP4/QK8_1_MMQ + m)*stride_y_block);
            for (int l = tid; l < ncols*(MMQ_TILE_Y_K/4); l += I) {
                ((int4 *) tile_y)[l] = by[l];
            }
            __syncthreads();

            const int * xq = tile_x   + row0*S + m*MMQ_TILE_NE_K;
            const float * xd = tile_x_d + row0*S + m*(MMQ_TILE_NE_K/QI8_1);

            if (use_dp4a) {
#pragma unroll
                for (int ib = 0; ib < MMQ_TILE_NE_K/QI8_1; ++ib) {
#pragma unroll
                    for (int j = 0; j < J; ++j) {
                        if (j >= ncols) {
                            break;
                        }
                        int sumi = 0;
#pragma unroll
                        for (int k = 0; k < QI8_1; ++k) {
                            sumi = ggml_cuda_dp4a(xq[threadIdx.x*S + ib*QI8_1 + k], tile_y[j*MMQ_TILE_Y_K + 4 + ib*QI8_1 + k], sumi);
                        }
                        sum[j] += xd[threadIdx.x*S + ib]*tile_y_d[j*MMQ_TILE_Y_K + ib]*((float) sumi);
                    }
                }
            } else {
#pragma unroll
                for (int ib = 0; ib < MMQ_TILE_NE_K/QI8_1; ++ib) {
                    wmma::fragment<wmma::matrix_a, 32, 8, 16, int8_t, wmma::row_major> A[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        wmma::load_matrix_sync(A[h], (const int8_t *) (xq + ib*QI8_1 + h*4), S*sizeof(int));
                    }
                    float dx[8];
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        dx[l] = xd[(pos.x[l]/8)*S + ib];
                    }

#pragma unroll
                    for (int j0 = 0; j0 < J; j0 += 8) {
                        if (j0 >= ncols) {
                            break;
                        }
                        wmma::fragment<wmma::accumulator, 32, 8, 16, int32_t> C;
                        wmma::fill_fragment(C, 0);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            wmma::fragment<wmma::matrix_b, 32, 8, 16, int8_t, wmma::col_major> B;
                            wmma::load_matrix_sync(B, (const int8_t *) (tile_y + j0*MMQ_TILE_Y_K + 4 + ib*QI8_1 + h*4),
                                MMQ_TILE_Y_K*sizeof(int));
                            wmma::mma_sync(C, A[h], B, C);
                        }
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            sum[j0 + l] += dx[l]*tile_y_d[(j0 + pos.x[l] % 8)*MMQ_TILE_Y_K + ib]*((float) C.x[l]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (use_dp4a) {
#pragma unroll
        for (int j = 0; j < J; ++j) {
            if (j < ncols) {
                dst[ids_shared[j]*stride_col_dst + row_dst + tid] = sum[j];
            }
        }
        return;
    }

#pragma unroll
    for (int l = 0; l < J; ++l) {
        const int j = (l/8)*8 + pos.x[l % 8] % 8;
        if (j < ncols) {
            dst[ids_shared[j]*stride_col_dst + row_dst + row0 + pos.x[l % 8]/8] = sum[l];
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ids_dst, tile_spec, dst, nblocks_x, stride_row_x, stride_channel_x, ncols_y, stride_col_dst, ncols_dp4a);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 720
}

// GGML_CUDA_VOLTA_MMQ_MXFP4: tile width 16 or 32, 0 disables the kernel (default: it is slower than mul_mat_q on Xavier)
static int mmq_volta_env_J() {
    static const int J = [] {
        const char * env = getenv("GGML_CUDA_VOLTA_MMQ_MXFP4");
        const int value = env != nullptr ? atoi(env) : 0;
        if (value != 0 && value != 16 && value != 32) {
            GGML_LOG_WARN("%s: GGML_CUDA_VOLTA_MMQ_MXFP4 must be 0, 16 or 32, using 0\n", __func__);
            return 0;
        }
        return value;
    }();
    return J;
}

// GGML_CUDA_VOLTA_MMQ_DP4A_COLS: tiles with up to this many columns use DP4A
static int mmq_volta_env_ncols_dp4a() {
    static const int ncols = [] {
        const char * env = getenv("GGML_CUDA_VOLTA_MMQ_DP4A_COLS");
        return env != nullptr ? atoi(env) : 2;
    }();
    return ncols;
}

int ggml_cuda_mmq_volta_get_J(const ggml_tensor * src0, const ggml_tensor * dst, const int cc, const size_t smpbo) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < 720 || cc >= GGML_CUDA_CC_TURING || ggml_cuda_highest_compiled_arch(cc) < 720) {
        return 0;
    }
    if (src0->type != GGML_TYPE_MXFP4 || dst->type != GGML_TYPE_F32) {
        return 0;
    }
    if (src0->ne[0] % MMQ_ITER_K != 0 || src0->ne[1] % MMQ_VOLTA_I != 0 || src0->ne[1]/MMQ_VOLTA_I > 65535) {
        return 0;
    }
    const int J = mmq_volta_env_J();
    return mmq_volta_nbytes_shared(J) <= smpbo ? J : 0;
}

template <int J>
static void launch_mul_mat_id_mxfp4_volta(const mmq_args & args, cudaStream_t stream) {
    const size_t nbytes_shared = mmq_volta_nbytes_shared(J);
    const dim3 block_nums(args.ntj, args.nrows_x/MMQ_VOLTA_I, 1);
    const dim3 block_dims(32, MMQ_VOLTA_NWARPS, 1);

    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_id_mxfp4_volta<J>, nbytes_shared);
    mul_mat_id_mxfp4_volta<J><<<block_nums, block_dims, nbytes_shared, stream>>>
        ((const block_mxfp4 *) args.x, args.y, args.ids_dst, args.tile_spec, (float *) args.dst,
         args.ncols_x/QK_MXFP4, args.stride_row_x, args.stride_channel_x, args.ncols_y, args.nrows_dst, mmq_volta_env_ncols_dp4a());
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_id_q_volta(const mmq_args & args, cudaStream_t stream) {
    GGML_ASSERT(args.type_x == GGML_TYPE_MXFP4 && args.type_dst == GGML_TYPE_F32 && args.ids_dst && !args.fusion.gate);
    switch (args.J_best) {
        case 16:
            launch_mul_mat_id_mxfp4_volta<16>(args, stream);
            break;
        case 32:
            launch_mul_mat_id_mxfp4_volta<32>(args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#else

int ggml_cuda_mmq_volta_get_J(const ggml_tensor * src0, const ggml_tensor * dst, const int cc, const size_t smpbo) {
    GGML_UNUSED_VARS(src0, dst, cc, smpbo);
    return 0;
}

void ggml_cuda_mul_mat_id_q_volta(const mmq_args & args, cudaStream_t stream) {
    GGML_UNUSED_VARS(args, stream);
    GGML_ABORT("fatal error");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
