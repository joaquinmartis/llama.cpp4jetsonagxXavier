#include "llama-output-split.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-graph-uid.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

static ggml_backend_t find_backend(const std::vector<ggml_backend_ptr> & backends, ggml_backend_dev_t dev) {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

// copies the rows through the host, a part at a time
// ids: the rows to copy in ascending order, nullptr for the first ones
static std::shared_ptr<llama_output_rows> copy_rows(const ggml_tensor * output, int64_t n_rows, ggml_backend_buffer_type_t buft, const std::vector<int32_t> * ids = nullptr) {
    auto rows = std::make_shared<llama_output_rows>();
    rows->ctx.reset(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    rows->w = ggml_new_tensor_2d(rows->ctx.get(), output->type, output->ne[0], n_rows);
    ggml_set_name(rows->w, "output.rows");
    if (ids) {
        rows->ids = ggml_new_tensor_1d(rows->ctx.get(), GGML_TYPE_I32, n_rows);
        ggml_set_name(rows->ids, "output.rows_ids");
    }
    rows->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(rows->ctx.get(), buft));
    if (!rows->buf) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(rows->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (ids) {
        ggml_backend_tensor_set(rows->ids, ids->data(), 0, ggml_nbytes(rows->ids));

        const size_t  row_size = output->nb[1];
        const int64_t n_part   = std::max<int64_t>(8*1024*1024/row_size, 1);
        std::vector<uint8_t> src(n_part*row_size);
        std::vector<uint8_t> dst;
        int64_t n_done = 0;
        for (int64_t row0 = 0; row0 < output->ne[1] && n_done < n_rows; row0 += n_part) {
            const int64_t row1 = std::min(row0 + n_part, output->ne[1]);
            ggml_backend_tensor_get(output, src.data(), row0*row_size, (row1 - row0)*row_size);
            dst.clear();
            for (int64_t i = n_done; i < n_rows && (*ids)[i] < row1; i++) {
                const uint8_t * row = src.data() + ((*ids)[i] - row0)*row_size;
                dst.insert(dst.end(), row, row + row_size);
            }
            if (!dst.empty()) {
                ggml_backend_tensor_set(rows->w, dst.data(), n_done*row_size, dst.size());
                n_done += dst.size()/row_size;
            }
        }
        return rows;
    }

    const size_t size = ggml_nbytes(rows->w);
    std::vector<uint8_t> data(std::min<size_t>(size, 8*1024*1024));
    for (size_t offs = 0; offs < size; offs += data.size()) {
        const size_t n = std::min(data.size(), size - offs);
        ggml_backend_tensor_get(output,  data.data(), offs, n);
        ggml_backend_tensor_set(rows->w, data.data(), offs, n);
    }
    return rows;
}

// only Latin-1 characters, and symbols from the general punctuation to the arrows and boxes
static bool is_latin_text(const std::string & text) {
    for (size_t i = 0; i < text.size(); ) {
        const uint8_t c = text[i];
        const size_t  n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : 0;
        if (n == 0 || i + n > text.size()) {
            return false;
        }
        uint32_t cp = n == 1 ? c : n == 2 ? c & 0x1F : c & 0x0F;
        for (size_t k = 1; k < n; k++) {
            if ((text[i + k] & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (text[i + k] & 0x3F);
        }
        if (cp >= 0x100 && (cp < 0x2000 || cp >= 0x2C00)) {
            return false;
        }
        i += n;
    }
    return true;
}

std::shared_ptr<llama_output_rows> llama_mtp_draft_rows(const llama_model & model) {
    const char * env = getenv("LLAMA_MTP_DRAFT_ROWS");
    long long n = 0;
    if (env == nullptr || sscanf(env, "%lld", &n) != 1 || n <= 0) {
        return nullptr;
    }
    const bool by_id = strstr(env, ":id") != nullptr;

    const ggml_tensor * output = model.output;
    if (model.arch != LLM_ARCH_NEMOCHONK || output == nullptr || output->buffer == nullptr || model.no_alloc() ||
            model.hparams.n_layer_nextn == 0 || output->ne[1] != (int64_t) model.vocab.n_tokens() ||
            model.w_scales.get(output) != nullptr || model.w_scales.get_input(output) != nullptr) {
        LLAMA_LOG_WARN("%s: LLAMA_MTP_DRAFT_ROWS is not supported by this model\n", __func__);
        return nullptr;
    }
    ggml_backend_dev_t dev = model.dev_layer(model.hparams.n_layer());
    if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        LLAMA_LOG_INFO("%s: not used, the MTP layer is not in a GPU\n", __func__);
        return nullptr;
    }

    const int64_t n_rows = std::min<int64_t>((n + 1023)/1024*1024, output->ne[1]);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    auto & rows = model.mtp_draft_rows;
    if (rows && rows->w->ne[1] == n_rows && rows->by_id == by_id && ggml_backend_buffer_get_type(rows->buf.get()) == buft) {
        return rows;
    }
    rows.reset();

    std::vector<int32_t> ids;
    std::vector<int32_t> others;
    for (int32_t id = 0; id < (int32_t) output->ne[1] && (int64_t) ids.size() < n_rows; id++) {
        (by_id || is_latin_text(model.vocab.token_to_piece(id)) ? ids : others).push_back(id);
    }
    others.resize(std::min<size_t>(others.size(), n_rows - ids.size()));
    ids.insert(ids.end(), others.begin(), others.end());
    std::sort(ids.begin(), ids.end());

    rows = copy_rows(output, n_rows, buft, &ids);
    if (!rows) {
        LLAMA_LOG_WARN("%s: not enough memory, the drafts use the whole output matrix\n", __func__);
        return nullptr;
    }
    rows->by_id = by_id;
    LLAMA_LOG_INFO("%s: %s chooses the drafts among %d of %d tokens, the last one is %d (%.1f MiB of weights)\n", __func__,
            ggml_backend_dev_name(dev), (int) n_rows, (int) output->ne[1], ids.back(), ggml_nbytes(rows->w)/1024.0/1024.0);
    return rows;
}

std::unique_ptr<llama_output_split> llama_output_split::create(const llama_model & model, const std::vector<ggml_backend_ptr> & backends) {
    const char * env = getenv("LLAMA_OUTPUT_SPLIT");
    long long n1 = 0;
    long long n2 = -1;
    if (env == nullptr || sscanf(env, "%lld,%lld", &n1, &n2) < 1 || n1 <= 0) {
        return nullptr;
    }

    // only the graph of this model can end before the output matrix
    const ggml_tensor * output = model.output;
    if (model.arch != LLM_ARCH_NEMOCHONK || output == nullptr || output->buffer == nullptr || model.no_alloc() || model.hparams.n_layer_all == 0) {
        LLAMA_LOG_WARN("%s: LLAMA_OUTPUT_SPLIT is not supported by this model\n", __func__);
        return nullptr;
    }

    auto split = std::make_unique<llama_output_split>();
    split->model          = &model;
    split->main_backend   = find_backend(backends, model.dev_output());
    split->remote_backend = find_backend(backends, model.dev_layer(0));

    ggml_backend_dev_t dev_main   = model.dev_output();
    ggml_backend_dev_t dev_remote = model.dev_layer(0);
    if (split->main_backend == nullptr || split->remote_backend == nullptr || dev_main == dev_remote ||
            ggml_backend_dev_type(dev_main)   == GGML_BACKEND_DEVICE_TYPE_CPU ||
            ggml_backend_dev_type(dev_remote) == GGML_BACKEND_DEVICE_TYPE_CPU ||
            ggml_backend_buffer_get_type(output->buffer) != ggml_backend_dev_buffer_type(dev_main) ||
            model.w_scales.get(output) != nullptr || model.w_scales.get_input(output) != nullptr) {
        LLAMA_LOG_INFO("%s: not used, the first layer and the output matrix have to be in two GPUs\n", __func__);
        return nullptr;
    }

    // whole blocks of rows, and at least one of them for each device
    const int64_t step  = 1024;
    const int64_t n_max = (output->ne[1] - 1)/step*step;
    const auto round = [&](long long n) { return std::min<int64_t>((std::max<long long>(n, 1) + step - 1)/step*step, n_max); };
    if (n_max <= 0) {
        LLAMA_LOG_WARN("%s: the vocabulary is too small\n", __func__);
        return nullptr;
    }
    split->n_rows[0] = round(n1);
    split->n_rows[1] = round(n2 > 0 ? n2 : n1*3/4);
    const int64_t n_rows_max = std::max(split->n_rows[0], split->n_rows[1]);

    ggml_backend_buffer_type_t buft_remote = ggml_backend_dev_buffer_type(dev_remote);
    ggml_backend_buffer_type_t buft_host   = ggml_backend_dev_host_buffer_type(dev_main);

    split->ev_x.reset(ggml_backend_event_new(dev_main));
    if (!split->ev_x || buft_host == nullptr) {
        LLAMA_LOG_WARN("%s: the output device has no events or no host memory\n", __func__);
        return nullptr;
    }

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        auto & rows = model.output_rows;
        if (!rows || rows->w->ne[1] < n_rows_max || ggml_backend_buffer_get_type(rows->buf.get()) != buft_remote) {
            rows.reset();
            rows = copy_rows(output, n_rows_max, buft_remote);
        }
        split->remote = rows;
    }

    const size_t size_x = N_OUTPUTS_MAX*output->ne[0]*sizeof(float);
    const size_t pad    = 4096;
    if (split->remote) {
        split->buf_main  .reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev_main), N_OUTPUTS_MAX*output->ne[1]*sizeof(float)));
        split->buf_remote.reset(ggml_backend_buft_alloc_buffer(buft_remote, GGML_PAD(size_x, pad) + N_OUTPUTS_MAX*n_rows_max*sizeof(float)));
        split->buf_host  .reset(ggml_backend_buft_alloc_buffer(buft_host, size_x));
    }
    if (!split->buf_main || !split->buf_remote || !split->buf_host) {
        LLAMA_LOG_WARN("%s: not enough memory, the output is not split\n", __func__);
        return nullptr;
    }

    char * base = (char *) ggml_backend_buffer_get_base(split->buf_remote.get());
    for (uint32_t n = 1; n <= N_OUTPUTS_MAX; n++) {
        split->remote_graphs[n - 1] = split->build(split->remote->w, 0, split->rows(n), n,
                split->buf_remote.get(), base, split->buf_remote.get(), base + GGML_PAD(size_x, pad));
    }

    LLAMA_LOG_INFO("%s: %s computes %d of %d logits with 1 output, %d with 2 to %u (%.1f MiB of weights)\n", __func__,
            ggml_backend_dev_name(dev_remote), (int) split->n_rows[0], (int) output->ne[1], (int) split->n_rows[1], N_OUTPUTS_MAX,
            ggml_nbytes(split->remote->w)/1024.0/1024.0);

    return split;
}

llama_output_split::graph llama_output_split::build(ggml_tensor * w, int64_t row0, int64_t n_rows, uint32_t n_outputs,
        ggml_backend_buffer_t buf_x, void * x, ggml_backend_buffer_t buf_res, void * res) const {
    graph g;
    g.ctx.reset(ggml_init({ 4*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true }));
    ggml_context * ctx = g.ctx.get();

    g.x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[0], n_outputs);
    ggml_set_name(g.x, "output_split.x");
    GGML_ASSERT(ggml_backend_tensor_alloc(buf_x, g.x, x) == GGML_STATUS_SUCCESS);

    ggml_tensor * view = ggml_view_2d(ctx, w, w->ne[0], n_rows, w->nb[1], row0*w->nb[1]);
    GGML_ASSERT(ggml_backend_view_init(view) == GGML_STATUS_SUCCESS);

    // the same operation as build_lora_mm
    g.res = ggml_mul_mat(ctx, view, g.x);
    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(g.res, GGML_PREC_BF16);
    }
    model->prec_policy.apply(g.res, model->output);
    ggml_set_name(g.res, "output_split.logits");
    ggml_set_output(g.res);
    GGML_ASSERT(ggml_backend_tensor_alloc(buf_res, g.res, res) == GGML_STATUS_SUCCESS);

    g.gf = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(g.gf, g.res);
    ggml_graph_renew_uid(g.gf);
    return g;
}

llama_output_split::graph_main & llama_output_split::get_main(const ggml_tensor * x, uint32_t n_outputs) {
    ggml_backend_buffer_t buf = x->view_src ? x->view_src->buffer : x->buffer;

    auto it = std::find_if(main_graphs.begin(), main_graphs.end(), [&](const graph_main & g) {
        return g.n_outputs == n_outputs && g.x_buf == buf && g.x_data == x->data;
    });
    if (it == main_graphs.end()) {
        if (main_graphs.size() >= 8) {
            // the backend can still be reading the graph
            ggml_backend_synchronize(main_backend);
            main_graphs.pop_back();
        }
        const int64_t row0 = rows(n_outputs);
        graph_main g;
        static_cast<graph &>(g) = build(model->output, row0, model->output->ne[1] - row0, n_outputs,
                buf, x->data, buf_main.get(), ggml_backend_buffer_get_base(buf_main.get()));
        g.n_outputs = n_outputs;
        g.x_buf     = buf;
        g.x_data    = x->data;
        it = main_graphs.insert(main_graphs.end(), std::move(g));
    }
    std::rotate(main_graphs.begin(), it, it + 1);
    return main_graphs.front();
}

bool llama_output_split::compute(const ggml_tensor * x, uint32_t n_outputs, float * logits) {
    const int64_t n_vocab = model->output->ne[1];
    const int64_t n_first = rows(n_outputs);

    GGML_ASSERT(n_outputs >= 1 && n_outputs <= N_OUTPUTS_MAX);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == model->output->ne[0] && ggml_nrows(x) == n_outputs);

    graph & here  = get_main(x, n_outputs);
    graph & there = remote_graphs[n_outputs - 1];

    // the output device does not wait for the copy of x or for the other device
    void * x_host = ggml_backend_buffer_get_base(buf_host.get());
    ggml_backend_tensor_get_async(main_backend, here.x, x_host, 0, ggml_nbytes(here.x));
    ggml_backend_event_record(ev_x.get(), main_backend);
    if (ggml_backend_graph_compute_async(main_backend, here.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    for (uint32_t i = 0; i < n_outputs; i++) {
        ggml_backend_tensor_get_async(main_backend, here.res, logits + i*n_vocab + n_first, i*here.res->nb[1], here.res->nb[1]);
    }

    ggml_backend_event_synchronize(ev_x.get());
    ggml_backend_tensor_set_async(remote_backend, there.x, x_host, 0, ggml_nbytes(there.x));
    if (ggml_backend_graph_compute_async(remote_backend, there.gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get_2d_async(remote_backend, there.res, logits, 0, there.res->nb[1], n_outputs, there.res->nb[1], n_vocab*sizeof(float));
    return true;
}
