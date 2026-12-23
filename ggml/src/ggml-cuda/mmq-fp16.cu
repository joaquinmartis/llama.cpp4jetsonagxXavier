#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmid.cuh"
#include "mmq-fp16.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdio>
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
    static constexpr int nround     = ksplit*rowsplit*8*NTILE;     // results of one tile of 8 columns per warp
    static constexpr int nstore     = NTILE*ld*int(sizeof(half))/(nround*int(sizeof(float))) < ntiles ?
        NTILE*ld*int(sizeof(half))/(nround*int(sizeof(float))) : ntiles; // tiles whose results fit in the space of the weights
    static constexpr size_t nbytes_shared = size_t(NTILE + rows)*ld*sizeof(half);
    static constexpr size_t nbytes_cols   = size_t(rows)*2*sizeof(int32_t);
    static_assert(nblocks % nthreads == 0, "bad number of threads");
    static_assert(ksplit <= 2, "bad number of groups");
    static_assert(size_t(ksplit*rowsplit*8*NTILE)*sizeof(float) <= size_t(NTILE*ld)*sizeof(half), "the results do not fit");
};

// The 17 bytes of a block are in 2 aligned pieces of 16 bytes, both have at least one of its bytes.
struct mxfp4_raw {
    uint4 lo, hi;
};

// q: the 16 bytes of data, returns the exponent byte
static __device__ __forceinline__ int mxfp4_unpack(const mxfp4_raw & raw, const uint32_t offset, uint32_t * q) {
    // move the block to the start of v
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
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // the data starts one byte after the exponent
        q[i] = __funnelshift_r(__funnelshift_r(v[i], v[i + 1], sh), __funnelshift_r(v[i + 1], v[i + 2], sh), 8);
    }
    return int((v[0] >> sh) & 0xFF);
}

// prmt with 4 byte selectors of 4 bits in s: bits 0-2 select a byte of hi:lo, bit 3 replaces the byte by 8 copies of its highest bit
static __device__ __forceinline__ uint32_t mxfp4_prmt(const uint32_t lo, const uint32_t hi, const uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(s));
    return r;
}

// A table for 4 bit values with 8 bytes for each sign needs 3 prmt for 4 values. With 2 tables of 8 bytes and the selectors q and
// q ^ 0x88888888, one of the 2 bytes comes from its table and the other one is 0 or 255. The bytes of the tables are chosen so that the
// sum of both minus a constant is the result for both signs, from 0 to 255: there is no carry between bytes and one add is enough.

// The 4 values of the low 16 bits of q as signed bytes, times 2. inv is q ^ 0x88888888.
// magnitude m > 0: (m + 127) + 0 - 127 = m and 255 + (128 - m) - 127 = 256 - m, for 0 both bytes of the tables are 127
static __device__ __forceinline__ int mxfp4_signed_bytes(const uint32_t q, const uint32_t inv) {
    return int(mxfp4_prmt(0x8281807F, 0x8B878583, q) + mxfp4_prmt(0x7D7E7F7F, 0x74787A7C, inv) - 0x7F7F7F7Fu);
}

template <bool fast>
static __device__ __forceinline__ void mxfp4_store_fp16(const mxfp4_raw & raw, const uint32_t offset, half * dst) {
    uint32_t data[4];
    const int e = mxfp4_unpack(raw, offset, data) - 127;

    // The low byte of the FP16 values 0, 0.5, 1, 1.5, 2, 3, 4, 6 is 0. The table has the high bytes with the exponent of the block added.
    // Exponents below -13 would need subnormal values: these weights are below 4e-4 and become 0.
    const int      e4 = 4*min(e, 13);
    const bool     ok = e >= -13;
    const uint32_t t0 = ok ? 0x3E3C3800u + uint32_t(e4)*0x01010100u : 0;
    const uint32_t t1 = ok ? 0x46444240u + uint32_t(e4)*0x01010101u : 0;
    const uint32_t t2 = t0 | 0x80808080u;
    const uint32_t t3 = t1 | 0x80808080u;
    const uint32_t t4 = t0 + 0x01010101u;
    const uint32_t t5 = t1 + 0x01010101u;

    uint32_t low[8], high[8]; // pairs of FP16 values from the low and from the high nibbles
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q   = data[i];
        const uint32_t sel = fast ? q ^ 0x88888888u : 0x32103210u | ((q & 0x88888888u) >> 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t b;
            if (fast) {
                // high byte m: (m + 128) + 0 - 128 = m and 255 + (m + 1) - 128 = m + 128
                b = mxfp4_prmt(t2, t3, q >> 16*h) + mxfp4_prmt(t4, t5, sel >> 16*h) - 0x80808080u;
            } else {
                const uint32_t pos = __byte_perm(t0, t1, q >> 16*h);
                const uint32_t neg = __byte_perm(t2, t3, q >> 16*h);
                b = __byte_perm(pos, neg, sel >> 16*h);
            }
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
// quick_end: the row of dst and the scale of each column are read once at the start, while the block waits for its first weights. At the end
// the results are written with 16 bytes per access and fewer barriers. dst has to be aligned to 16 bytes.
template <typename C, bool fast, bool quick_end>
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

    float   * col_scale = (float   *) (ys + C::rows*C::ld);
    int32_t * col_dst   = (int32_t *) (col_scale + C::rows);
    if (quick_end && tid < ncols) {
        col_dst  [tid] = ids_dst[ts.col_low + tid];
        col_scale[tid] = y_scale[ids_src1[ts.col_low + tid]];
    }

    for (int k0 = 0; k0 < ne00; k0 += C::ktile) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < C::nw; ++i) {
            const int l = i*C::nthreads + tid;
            constexpr int per_row = C::ktile/QK_MXFP4;
            mxfp4_store_fp16<fast>(next_x[i], x_block(i, k0) & 15, ws + (l/per_row)*C::ld + (l % per_row)*QK_MXFP4);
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
    if (quick_end) {
#pragma unroll
        for (int t0 = 0; t0 < C::ntiles; t0 += C::nstore) {
            __syncthreads();
#pragma unroll
            for (int t = t0; t < t0 + C::nstore && t < C::ntiles; ++t) {
                if (rgroup*C::ntiles + t < ntiles) {
                    wmma::store_matrix_sync(res + (t - t0)*C::nround + (rgroup*C::ksplit + khalf)*8*NTILE + slice*32, acc[t], NTILE, wmma::mem_row_major);
                }
            }
            __syncthreads();
#pragma unroll
            for (int t = t0; t < t0 + C::nstore && t < C::ntiles; ++t) {
#pragma unroll
                for (int i = 0; i < 2/C::ksplit; ++i) {
                    const int l   = i*C::nthreads + tid; // 4 rows each
                    const int rg  = l/(2*NTILE);
                    const int c   = (l/(NTILE/4)) % 8;
                    const int col = (rg*C::ntiles + t)*8 + c;
                    if (col < ncols) {
                        const float4 * src = (const float4 *) (res + (t - t0)*C::nround + rg*C::ksplit*8*NTILE) + l % (2*NTILE);
                        float4 v = src[0];
#pragma unroll
                        for (int h = 1; h < C::ksplit; ++h) {
                            const float4 w = src[h*2*NTILE];
                            v = make_float4(v.x + w.x, v.y + w.y, v.z + w.z, v.w + w.w);
                        }
                        const float s = col_scale[col];
                        ((float4 *) (dst + col_dst[col]*stride_dst + row0))[l % (NTILE/4)] = make_float4(v.x*s, v.y*s, v.z*s, v.w*s);
                    }
                }
            }
        }
        return;
    }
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

static constexpr int MMQ_FP16_DP4A_NTHREADS = NTILE;

static constexpr size_t mmq_fp16_dp4a_nbytes_shared(const int width, const int ne00) {
    return size_t(width)*(ne00 + ne00/QK_MXFP4*sizeof(float));
}

// For tiles with few columns: a CUDA block multiplies NTILE rows of one expert with up to width <= COLS columns.
// The columns are quantized to 8 bits once per CUDA block, with one scale per 32 values like in Q8_1.
// The MXFP4 blocks of a row are spread over up to 32 threads that add their sums at the end of the row.
template <int COLS, bool fast>
__launch_bounds__(MMQ_FP16_DP4A_NTHREADS, COLS <= 4 ? 7 : 5) // registers
static __global__ void mul_mat_id_mxfp4_dp4a(
        const char * __restrict__ x, const half * __restrict__ y, const float * __restrict__ y_scale,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        float * __restrict__ dst, const int ne00, const int64_t nb01, const int64_t nb02, const int64_t stride_dst, const int width) {
    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.y];
    const int ncols = ts.col_high - ts.col_low;
    if (ncols == 0) {
        return;
    }

    extern __shared__ __align__(16) char data_mmq_fp16_dp4a[];
    const int nb = ne00/QK_MXFP4;
    int4  * yq = (int4  *) data_mmq_fp16_dp4a; // [width][2][nb]: the first and the last 16 values of each group of 32
    float * yd = (float *) (yq + width*2*nb);  // [width][nb]

    const int tid = threadIdx.x;
    for (int l = tid; l < ncols*nb; l += MMQ_FP16_DP4A_NTHREADS) {
        const int      c = l/nb;
        const int      g = l % nb;
        const half2  * s = (const half2 *) (y + int64_t(ids_src1[ts.col_low + c])*ne00 + g*QK_MXFP4);
        float2 v[QK_MXFP4/2];
        float  m = 0.0f;
#pragma unroll
        for (int i = 0; i < QK_MXFP4/2; ++i) {
            v[i] = __half22float2(s[i]);
            m    = fmaxf(m, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
        }
        const float d  = m/127.0f;
        const float id = m > 0.0f ? 127.0f/m : 0.0f;
        int w[QK_MXFP4/4];
#pragma unroll
        for (int i = 0; i < QK_MXFP4/4; ++i) {
            const uint32_t a0 = __float2int_rn(v[2*i + 0].x*id) & 0xFF;
            const uint32_t a1 = __float2int_rn(v[2*i + 0].y*id) & 0xFF;
            const uint32_t a2 = __float2int_rn(v[2*i + 1].x*id) & 0xFF;
            const uint32_t a3 = __float2int_rn(v[2*i + 1].y*id) & 0xFF;
            w[i] = int(a0 | (a1 << 8) | (a2 << 16) | (a3 << 24));
        }
        if (fast) {
            // the order of the 4 bit values: the low 4 bits of a byte are value j, the high 4 bits are value j + 16
            int o[QK_MXFP4/4];
#pragma unroll
            for (int i = 0; i < QK_MXFP4/8; ++i) {
                o[2*i + 0] = __byte_perm(w[i], w[i + 4], 0x5140);
                o[2*i + 1] = __byte_perm(w[i], w[i + 4], 0x7362);
            }
            yq[(2*c + 0)*nb + g] = make_int4(o[0], o[2], o[4], o[6]);
            yq[(2*c + 1)*nb + g] = make_int4(o[1], o[3], o[5], o[7]);
        } else {
            yq[(2*c + 0)*nb + g] = make_int4(w[0], w[1], w[2], w[3]);
            yq[(2*c + 1)*nb + g] = make_int4(w[4], w[5], w[6], w[7]);
        }
        yd[c*nb + g]         = d;
    }
    __syncthreads();

    // nlanes threads share a row, each has nper of its blocks. A warp has 32 rows, 32/nlanes at a time.
    const int nlanes = min(32, nb & -nb);
    const int nper   = nb/nlanes;
    const int lane   = tid % 32;
    const int part   = lane % nlanes;
    const int row0   = blockIdx.x*NTILE;
    const int row1   = (tid/32)*32 + lane/nlanes;
    const char * x0  = x + ts.expert*nb02 + (row0 + row1)*nb01 + part*sizeof(block_mxfp4);

    constexpr int DEPTH = 2; // nb is a multiple of 4
    mxfp4_raw next[DEPTH];
    uint32_t  next_offset[DEPTH];
    int load_row = 0;
    int load_p   = 0;
    const auto load = [&]() {
#pragma unroll
        for (int i = 0; i < DEPTH; ++i) {
            const uintptr_t p = (uintptr_t) (x0 + load_row*nb01 + load_p*nlanes*sizeof(block_mxfp4));
            const uint4   * a = (const uint4 *) (p & ~(uintptr_t) 15);
            next[i].lo     = __ldg(a);
            next[i].hi     = __ldg(a + 1);
            next_offset[i] = p & 15;
            if (++load_p == nper) {
                load_p    = 0;
                load_row += 32/nlanes;
            }
        }
    };

    float sum[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        sum[c] = 0.0f;
    }

    // with fast, x has the values 0, 16, 1, 17 of the 8 values and y has 2, 18, 3, 19
    const auto values = [](const uint32_t q) {
        if (fast) {
            const uint32_t inv = q ^ 0x88888888u;
            return make_int2(mxfp4_signed_bytes(q, inv), mxfp4_signed_bytes(q >> 16, inv >> 16));
        }
        return get_int_from_table_16(q, kvalues_mxfp4);
    };

    load();
    int row = 0;
    int p   = 0;
    for (int step = 0; step < nb; step += DEPTH) {
        mxfp4_raw raw[DEPTH];
        uint32_t  offset[DEPTH];
#pragma unroll
        for (int i = 0; i < DEPTH; ++i) {
            raw[i]    = next[i];
            offset[i] = next_offset[i];
        }
        if (step + DEPTH < nb) {
            load();
        }
#pragma unroll
        for (int i = 0; i < DEPTH; ++i) {
            uint32_t q[4];
            const float dx = ggml_cuda_e8m0_to_fp32(mxfp4_unpack(raw[i], offset[i], q))*0.5f; // the values of the table are doubled
            const int2  v0 = values(q[0]);
            const int2  v1 = values(q[1]);
            const int2  v2 = values(q[2]);
            const int2  v3 = values(q[3]);
            const int   g  = p*nlanes + part;
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                if (c < ncols) {
                    const int4 y0 = yq[(2*c + 0)*nb + g];
                    const int4 y1 = yq[(2*c + 1)*nb + g];
                    int sumi = ggml_cuda_dp4a(v0.x, y0.x, 0);
                    sumi = ggml_cuda_dp4a(v1.x, y0.y, sumi);
                    sumi = ggml_cuda_dp4a(v2.x, y0.z, sumi);
                    sumi = ggml_cuda_dp4a(v3.x, y0.w, sumi);
                    sumi = ggml_cuda_dp4a(v0.y, y1.x, sumi);
                    sumi = ggml_cuda_dp4a(v1.y, y1.y, sumi);
                    sumi = ggml_cuda_dp4a(v2.y, y1.z, sumi);
                    sumi = ggml_cuda_dp4a(v3.y, y1.w, sumi);
                    sum[c] += dx*yd[c*nb + g]*float(sumi);
                }
            }
            if (++p == nper) {
#pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    if (c < ncols) {
                        for (int d = nlanes/2; d > 0; d /= 2) {
                            sum[c] += __shfl_xor_sync(0xFFFFFFFF, sum[c], d, 32);
                        }
                        if (part == 0) {
                            dst[ids_dst[ts.col_low + c]*stride_dst + row0 + row1 + row] = sum[c]*y_scale[ids_src1[ts.col_low + c]];
                        }
                        sum[c] = 0.0f;
                    }
                }
                p    = 0;
                row += 32/nlanes;
            }
        }
    }
}

static constexpr int MMQ_FP16_Y_NTHREADS = 256;
static constexpr int MMQ_FP16_Y_NVAL     = 16; // values per thread

// Rows of src1 to FP16. A power of 2 brings the largest value of each row to [1, 2), so FP16 cannot overflow and the scaling is exact.
// With has_act the activation is applied first, with the same operations as the kernels of SCALE + TANH + SCALE and RELU + SQR.
static __device__ __forceinline__ float mmq_fp16_act(const float x, const ggml_cuda_mmq_fp16_act act) {
    const float r = fmaxf(tanhf(act.scale * x) * act.softcap, 0.0f);
    return r * r;
}

template <bool has_act>
__launch_bounds__(MMQ_FP16_Y_NTHREADS)
static __global__ void mmq_fp16_convert_y(
        const char * __restrict__ src, half * __restrict__ dst, float * __restrict__ scale, const int ne0, const int ne1, const size_t nb1, const size_t nb2,
        const ggml_cuda_mmq_fp16_act act) {
    __shared__ float warp_max[MMQ_FP16_Y_NTHREADS/32];

    const int   row = blockIdx.y*ne1 + blockIdx.x;
    const float4 * s = (const float4 *) (src + blockIdx.y*nb2 + blockIdx.x*nb1);

    float4 v[MMQ_FP16_Y_NVAL/4];
    float  m = 0.0f;
#pragma unroll
    for (int i = 0; i < MMQ_FP16_Y_NVAL/4; ++i) {
        const int l = i*MMQ_FP16_Y_NTHREADS + threadIdx.x;
        v[i] = l < ne0/4 ? s[l] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_act) {
            v[i].x = mmq_fp16_act(v[i].x, act);
            v[i].y = mmq_fp16_act(v[i].y, act);
            v[i].z = mmq_fp16_act(v[i].z, act);
            v[i].w = mmq_fp16_act(v[i].w, act);
        }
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

typedef void (*mmq_fp16_launch_t)(
        const ggml_tensor * src0, const half * y, const float * y_scale, const int32_t * ids_src1, const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec, int n_tiles, int width, ggml_tensor * dst, cudaStream_t stream);

// GGML_CUDA_VOLTA_MMQ_FP16_END=1: shorter end of the blocks (see mul_mat_id_mxfp4_fp16), the values are the same.
// It is read for each operation, so that test-backend-ops can compare values without loading the weights again.
static bool mmq_fp16_quick_end() {
    const char * env = getenv("GGML_CUDA_VOLTA_MMQ_FP16_END");
    return env != nullptr && atoi(env) != 0;
}

template <typename C, bool fast, bool quick_end>
static void launch_mul_mat_id_mxfp4_fp16(
        const ggml_tensor * src0, const half * y, const float * y_scale, const int32_t * ids_src1, const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int n_tiles, const int width, ggml_tensor * dst, cudaStream_t stream) {
    GGML_ASSERT(width <= C::rows);
    const dim3 block_nums(src0->ne[1]/NTILE, n_tiles, 1);
    if (quick_end && ((uintptr_t) dst->data % 16 != 0 || dst->nb[1] % 16 != 0)) {
        launch_mul_mat_id_mxfp4_fp16<C, fast, false>(src0, y, y_scale, ids_src1, ids_dst, tile_spec, n_tiles, width, dst, stream);
        return;
    }
    const size_t nbytes_shared = C::nbytes_shared + (quick_end ? C::nbytes_cols : 0);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_id_mxfp4_fp16<C, fast, quick_end>), nbytes_shared);
    mul_mat_id_mxfp4_fp16<C, fast, quick_end><<<block_nums, C::nthreads, nbytes_shared, stream>>>(
        (const char *) src0->data, y, y_scale, ids_src1, ids_dst, tile_spec, (float *) dst->data,
        src0->ne[0], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

template <int COLS, bool fast>
static void launch_mul_mat_id_mxfp4_dp4a(
        const ggml_tensor * src0, const half * y, const float * y_scale, const int32_t * ids_src1, const int32_t * ids_dst,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int n_tiles, const int width, ggml_tensor * dst, cudaStream_t stream) {
    GGML_ASSERT(width <= COLS);
    const dim3 block_nums(src0->ne[1]/NTILE, n_tiles, 1);
    const size_t nbytes_shared = mmq_fp16_dp4a_nbytes_shared(width, src0->ne[0]);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_id_mxfp4_dp4a<COLS, fast>), mmq_fp16_dp4a_nbytes_shared(COLS, MMQ_FP16_Y_NTHREADS*MMQ_FP16_Y_NVAL));
    mul_mat_id_mxfp4_dp4a<COLS, fast><<<block_nums, MMQ_FP16_DP4A_NTHREADS, nbytes_shared, stream>>>(
        (const char *) src0->data, y, y_scale, ids_src1, ids_dst, tile_spec, (float *) dst->data,
        src0->ne[0], src0->nb[1], src0->nb[2], dst->nb[1]/sizeof(float), width);
    CUDA_CHECK(cudaGetLastError());
}

#define MMQ_FP16_LAUNCH(...) { launch_mul_mat_id_mxfp4_fp16<__VA_ARGS__, false, false>, launch_mul_mat_id_mxfp4_fp16<__VA_ARGS__, true, false>, \
    launch_mul_mat_id_mxfp4_fp16<__VA_ARGS__, false, true> }

// GGML_CUDA_VOLTA_MMQ_FP16_OPEN=1: open the weights with fewer instructions, the values are the same.
// It is read for each operation, so that test-backend-ops can compare values without loading the weights again.
static bool mmq_fp16_fast_open() {
    const char * env = getenv("GGML_CUDA_VOLTA_MMQ_FP16_OPEN");
    return env != nullptr && atoi(env) != 0;
}

// The kernels for tiles of more than 8 columns. split: number of groups of 4 warps that share the K of a step (width 16) or the columns.
static const struct {
    int width, ktile, split;
    mmq_fp16_launch_t launch[3]; // [1]: fast, [2]: quick_end
} mmq_fp16_kernels[] = {
    { 16,  32, 1, MMQ_FP16_LAUNCH(mmq_fp16_config<16,  32, 1, 1, 8>) },
    { 16,  64, 1, MMQ_FP16_LAUNCH(mmq_fp16_config<16,  64, 1, 1, 4>) },
    { 16,  64, 2, MMQ_FP16_LAUNCH(mmq_fp16_config<16,  64, 2, 1, 3>) },
    { 16, 128, 2, MMQ_FP16_LAUNCH(mmq_fp16_config<16, 128, 2, 1, 2>) },
    { 32,  32, 1, MMQ_FP16_LAUNCH(mmq_fp16_config<32,  32, 1, 1, 7>) },
    { 32,  64, 1, MMQ_FP16_LAUNCH(mmq_fp16_config<32,  64, 1, 1, 4>) },
    { 32,  64, 2, MMQ_FP16_LAUNCH(mmq_fp16_config<32,  64, 1, 2, 3>) },
    { 32, 128, 2, MMQ_FP16_LAUNCH(mmq_fp16_config<32, 128, 1, 2, 2>) },
    { 48,  64, 1, MMQ_FP16_LAUNCH(mmq_fp16_config<48,  64, 1, 1, 3>) },
    { 48,  64, 2, MMQ_FP16_LAUNCH(mmq_fp16_config<48,  64, 1, 2, 2>) },
    { 64,  64, 1, MMQ_FP16_LAUNCH(mmq_fp16_config<64,  64, 1, 1, 2>) },
    { 64,  64, 2, MMQ_FP16_LAUNCH(mmq_fp16_config<64,  64, 1, 2, 2>) },
};

struct mmq_fp16_tiles {
    int n = 0;
    int width[MM_IDS_MAX_WIDTHS]; // ascending
    mmq_fp16_launch_t launch[MM_IDS_MAX_WIDTHS];

    bool add(const int w, const int ktile, const int split) {
        if (n == MM_IDS_MAX_WIDTHS || w < 1 || (n > 0 && w <= width[n - 1])) {
            return false;
        }
        const bool fast = mmq_fp16_fast_open();
        mmq_fp16_launch_t f = nullptr;
        if (ktile == 0) {
            static const mmq_fp16_launch_t dp4a[2][2] = {
                { launch_mul_mat_id_mxfp4_dp4a<4, false>, launch_mul_mat_id_mxfp4_dp4a<4, true> },
                { launch_mul_mat_id_mxfp4_dp4a<8, false>, launch_mul_mat_id_mxfp4_dp4a<8, true> },
            };
            f = w <= 8 ? dp4a[w > 4][fast] : nullptr;
        }
        for (const auto & k : mmq_fp16_kernels) {
            if (k.width == w && k.ktile == ktile && k.split == split) {
                f = k.launch[mmq_fp16_quick_end() ? 2 : fast];
            }
        }
        if (f == nullptr) {
            return false;
        }
        width [n] = w;
        launch[n] = f;
        ++n;
        return true;
    }

    // comma separated list of columns:ktile[:split]
    bool parse(const char * s) {
        n = 0;
        while (true) {
            int w = 0, ktile = 0, split = 0, len = 0;
            if (sscanf(s, "%d:%d%n", &w, &ktile, &len) != 2) {
                return false;
            }
            s += len;
            if (*s == ':') {
                if (sscanf(s, ":%d%n", &split, &len) != 1) {
                    return false;
                }
                s += len;
            } else {
                split = ktile == 128 ? 2 : 1;
            }
            if (!add(w, ktile, split)) {
                return false;
            }
            if (*s == '\0') {
                return true;
            }
            if (*s++ != ',') {
                return false;
            }
        }
    }
};

// GGML_CUDA_VOLTA_MMQ_FP16_TILES: the tiles of an expert as list of columns:ktile[:split], for example 4:0,16:64,32:64,64:64:2.
// The columns of an expert are divided into tiles of the widest entry and one tile of the smallest entry that holds the rest.
// ktile is 0 for DP4A (up to 8 columns), otherwise see mmq_fp16_kernels. The default is 16:k,32:k with the k of GGML_CUDA_VOLTA_MMQ_FP16.
// GGML_CUDA_VOLTA_MMQ_FP16_TILES_UP (more rows than K) and GGML_CUDA_VOLTA_MMQ_FP16_TILES_DOWN are only for one shape.
// They are read for each operation, so that test-backend-ops can compare values without loading the weights again.
static mmq_fp16_tiles mmq_fp16_get_tiles(const ggml_tensor * src0) {
    mmq_fp16_tiles tiles;
    const char * env = getenv(src0->ne[1] > src0->ne[0] ? "GGML_CUDA_VOLTA_MMQ_FP16_TILES_UP" : "GGML_CUDA_VOLTA_MMQ_FP16_TILES_DOWN");
    if (env == nullptr || *env == '\0') {
        env = getenv("GGML_CUDA_VOLTA_MMQ_FP16_TILES");
    }
    if (env != nullptr && *env != '\0') {
        if (tiles.parse(env)) {
            return tiles;
        }
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: bad list of tiles '%s', using the default\n", __func__, env);
            warned = true;
        }
    }
    const int ktile = std::abs(mmq_fp16_env());
    tiles.n = 0;
    GGML_ASSERT(tiles.add(16, ktile, ktile == 128 ? 2 : 1) && tiles.add(32, ktile, ktile == 128 ? 2 : 1));
    return tiles;
}

// GGML_CUDA_VOLTA_MMQ_FP16_MIN=N: use the kernels from N tokens on. By default they are used with more than 32 tokens and more than 2 columns
// per expert on average, that is with 103 tokens or more for 10 of 512 experts. MMVQ and MMQ take fewer tokens.
// With few tokens most experts have 1 to 4 columns, so the list of tiles should have an entry for DP4A.
// It is read for each operation, so that test-backend-ops can compare values without loading the weights again.
static bool mmq_fp16_enough_tokens(const ggml_tensor * src0, const ggml_tensor * ids) {
    const char * env = getenv("GGML_CUDA_VOLTA_MMQ_FP16_MIN");
    const int    n   = env != nullptr ? atoi(env) : 0;
    if (n > 0) {
        return ids->ne[1] >= n;
    }
    return ids->ne[1] > 32 && ids->ne[0]*ids->ne[1] > 2*src0->ne[2];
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
        mmq_fp16_enough_tokens(src0, ids);
}

void ggml_cuda_mul_mat_id_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mmq_fp16_act * act) {
    cudaStream_t stream = ctx.stream();

    const int64_t n_experts   = src0->ne[2];
    const int64_t n_used      = ids->ne[0];
    const int64_t n_tokens    = ids->ne[1];
    const int64_t ne_get_rows = n_used*n_tokens;
    const int64_t nrows_y     = src1->ne[1]*src1->ne[2];

    ggml_cuda_pool_alloc<half>  y(ctx.pool(), nrows_y*src1->ne[0]);
    ggml_cuda_pool_alloc<float> y_scale(ctx.pool(), nrows_y);
    const auto convert_y = act != nullptr ? mmq_fp16_convert_y<true> : mmq_fp16_convert_y<false>;
    convert_y<<<dim3(src1->ne[1], src1->ne[2], 1), MMQ_FP16_Y_NTHREADS, 0, stream>>>(
        (const char *) src1->data, y.get(), y_scale.get(), src1->ne[0], src1->ne[1], src1->nb[1], src1->nb[2],
        act != nullptr ? *act : ggml_cuda_mmq_fp16_act{});
    CUDA_CHECK(cudaGetLastError());

    // one tile per expert, then the tiles for the kernels
    const mmq_fp16_tiles kernels = mmq_fp16_get_tiles(src0);
    ggml_cuda_mm_ids_widths widths;
    for (int i = 0; i < kernels.n; ++i) {
        widths.add(kernels.width[i], n_experts, ne_get_rows);
    }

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

    // the wide tiles take longer, so they go first
    for (int i = kernels.n - 1; i >= 0; --i) {
        if (widths.size[i] > 0) {
            kernels.launch[i](src0, y.get(), y_scale.get(), ids_src1.get(), ids_dst.get(),
                tiles.get() + widths.offset[i], widths.size[i], kernels.width[i], dst, stream);
        }
    }
}

#else

bool ggml_cuda_should_use_mmq_fp16(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
}

void ggml_cuda_mul_mat_id_fp16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mmq_fp16_act * act) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, act);
    GGML_ABORT("fatal error");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
