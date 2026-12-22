#pragma once

#include <algorithm>

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

// The min picks the one-tile-per-column layout when it uses no more tiles than seam + expert tiles, see mm_ids_helper.
static inline int64_t ggml_cuda_mm_ids_n_tiles(const int64_t n_experts, const int64_t ne_get_rows, const int64_t tile_width) {
    return std::min(ne_get_rows, (ne_get_rows + tile_width - 1) / tile_width + n_experts);
}

static inline bool ggml_cuda_mm_ids_tiles_by_col(const int64_t n_experts, const int64_t ne_get_rows, const int64_t tile_width) {
    return ggml_cuda_mm_ids_n_tiles(n_experts, ne_get_rows, tile_width) == ne_get_rows;
}

// dst has the type type_dst, the dst strides are in units of its values
void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst,
        cudaStream_t stream);

// The tiles of one MUL_MAT_ID with several tile widths: one list per width, the unused elements at the end of a list are empty tiles.
static constexpr int MM_IDS_MAX_WIDTHS = 4;

struct ggml_cuda_mm_ids_widths {
    int n = 0;                     // number of widths
    int width [MM_IDS_MAX_WIDTHS]; // ascending
    int offset[MM_IDS_MAX_WIDTHS]; // start of the list in tile_spec
    int size  [MM_IDS_MAX_WIDTHS]; // upper bound for the number of tiles, they are only counted on the device

    int n_tiles() const {
        return n == 0 ? 0 : offset[n - 1] + size[n - 1];
    }

    void add(const int w, const int64_t n_experts, const int64_t ne_get_rows) {
        // a tile has more columns than the next smaller width, only the widest tiles can occur more than once per expert
        offset[n] = n_tiles();
        width [n] = w;
        size  [n] = ne_get_rows / (n == 0 ? 1 : width[n - 1] + 1);
        if (n > 0) {
            size[n - 1] = std::min<int64_t>(size[n - 1], n_experts);
            offset[n]   = offset[n - 1] + size[n - 1];
        }
        ++n;
    }
};

// Splits the columns of each expert (tile_spec_experts, one tile per expert) into tiles of the widest width
// and one tile of the smallest width that holds the rest. counts needs widths.n elements.
void ggml_cuda_launch_mm_ids_split(
        const ggml_cuda_mm_id_tile_spec * tile_spec_experts, int n_tile_spec_experts,
        const ggml_cuda_mm_ids_widths & widths, ggml_cuda_mm_id_tile_spec * tile_spec, int32_t * counts, cudaStream_t stream);
