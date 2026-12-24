#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// a copy of the first rows of the output matrix in another device, with the same bytes. kept by the model for all its contexts
struct llama_output_rows {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *           w = nullptr;
    ggml_tensor *           ids = nullptr; // I32, the token of each row. nullptr: row i is token i
    bool                    by_id = false; // see llama_mtp_draft_rows()
};

// [TAG_MTP_DRAFT_ROWS] LLAMA_MTP_DRAFT_ROWS=N[:id]: the device of the MTP layer has a copy of N rows of the output matrix, with the same
// bytes, and chooses the draft among their tokens, so a draft does not go through the output device. The first N tokens by id with only
// Latin-1 characters and symbols, or with ":id" the first N of all. nullptr if it is off or it cannot be used
std::shared_ptr<llama_output_rows> llama_mtp_draft_rows(const llama_model & model);

// [TAG_OUTPUT_SPLIT] LLAMA_OUTPUT_SPLIT=N[,M]: the device of the first layer computes the first N logits of a token, while the output
// device computes the others. M is for 2 to 4 outputs in one ubatch, by default 3/4 of N. 0 or unset turns it off. The weights are the
// original ones and the logits are the same. The graph of the model ends at the input of the output matrix: the multiplications run
// here, outside of the scheduler, which would run one device after the other
struct llama_output_split {
    static constexpr uint32_t N_OUTPUTS_MAX = 4;

    // compute() waits for both devices, so with more tokens than this the output is a part of the graph: the parts of a prompt overlap in the
    // devices, also when each of them has an output (llama-bench), and the few ms of the output are little there
    static constexpr uint32_t N_TOKENS_MAX = 16;

    // nullptr if it is off or it cannot be used
    static std::unique_ptr<llama_output_split> create(const llama_model & model, const std::vector<ggml_backend_ptr> & backends);

    // x: [n_embd, n_outputs] in the output device, already queued. logits: n_vocab for each output, in host memory
    // the logits are ready after both backends are synchronized
    bool compute(const ggml_tensor * x, uint32_t n_outputs, float * logits);

private:
    struct graph {
        ggml_context_ptr ctx;
        ggml_cgraph *    gf  = nullptr;
        ggml_tensor *    x   = nullptr;
        ggml_tensor *    res = nullptr;
    };

    // a graph for the input of the output device, which can be at another address in each graph of the model
    struct graph_main : graph {
        uint32_t              n_outputs = 0;
        ggml_backend_buffer_t x_buf     = nullptr;
        void *                x_data    = nullptr;
    };

    graph build(ggml_tensor * w, int64_t row0, int64_t n_rows, uint32_t n_outputs, ggml_backend_buffer_t buf_x, void * x, ggml_backend_buffer_t buf_res, void * res) const;
    graph_main & get_main(const ggml_tensor * x, uint32_t n_outputs);

    int64_t rows(uint32_t n_outputs) const { return n_outputs == 1 ? n_rows[0] : n_rows[1]; }

    const llama_model * model = nullptr;

    int64_t n_rows[2] = {};

    std::shared_ptr<llama_output_rows> remote; // before the graphs and buffers

    ggml_backend_t main_backend   = nullptr;
    ggml_backend_t remote_backend = nullptr;

    ggml_backend_buffer_ptr buf_main;   // results
    ggml_backend_buffer_ptr buf_remote; // input, results
    ggml_backend_buffer_ptr buf_host;   // input
    ggml_backend_event_ptr  ev_x;

    graph                   remote_graphs[N_OUTPUTS_MAX];
    std::vector<graph_main> main_graphs; // the last used one first
};
