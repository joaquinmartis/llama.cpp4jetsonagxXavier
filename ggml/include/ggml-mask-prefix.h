#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// ggml_top_k_mask() for a mask that is 0 in the first n_visible cells of each row and -inf in the rest, without that mask in memory
// ggml_lightning_indexer() takes the same n_visible as its mask
//
// n_visible: [1,     m1,  m2,  m3]  i32
// top_k:     [n_top, ne1, ne2, ne3] i32
// res:       [n_kv,  ne1, ne2, ne3] f16
GGML_API struct ggml_tensor * ggml_top_k_mask_prefix(
        struct ggml_context * ctx,
        struct ggml_tensor  * n_visible,
        struct ggml_tensor  * top_k,
        int64_t               n_kv);

// the result of ggml_top_k() has no order, and it can change from run to run. With this, each row is in ascending order of the indices
GGML_API void ggml_top_k_set_ascending(struct ggml_tensor * top_k);

#ifdef __cplusplus
}
#endif
