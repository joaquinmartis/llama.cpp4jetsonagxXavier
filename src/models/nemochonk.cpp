#include "models.h"

#include "ggml-mask-prefix.h"
#include "llama-output-split.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    // --lazy-mode on: keep the embeddings in the page cache instead of pinned memory (816 MiB for Nano)
    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, TENSOR_READ_LAZY);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const auto nf = nextn_flags(ml);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            // the weights of the same input one after the other in memory, for LLAMA_GDN_JOIN
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_gate_inp_bf16 = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "bf16",   i), {n_embd, n_expert}, flags | TENSOR_NOT_REQUIRED);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    auto * inp = build_inp_mem_hybrid();
    n_visible = build_n_visible(inp);
    auto * ids = build_inp_out_ids();
    // the last layer has to compute its state for all rows, but the rest only for the rows of the outputs
    static const bool crop_last_layer = [] {
        const char * env = getenv("LLAMA_CROP_LAST_LAYER");
        return env != nullptr && atoi(env) != 0;
    }();
    auto * crop = !draft && crop_before_nextn(ids) ? ids : nullptr;
    auto * x = draft ? build_mtp(inp, ids) : build_trunk(inp, crop_last_layer ? crop : nullptr);
    if (crop && !crop_last_layer) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    if (split_output) {
        res->split_output = true;
        return;
    }
    // LLAMA_MTP_VOCAB=N: the draft chooses among the first N tokens, the output is what costs the most in it. The target checks the draft
    // against all of them, so it only changes the acceptance. Only when the draft is sampled here, a host sampler needs all the logits
    bool sampled = draft && loras->empty() && !samplers.empty();
    for (uint32_t i = 0; sampled && i < ubatch.n_tokens; ++i) {
        sampled = !ubatch.output || !ubatch.output[i] || samplers.count(ubatch.seq_id[i][0]) > 0;
    }
    // [TAG_MTP_DRAFT_ROWS] the same without the output device
    if (sampled && draft_rows) {
        res->t_logits     = ggml_mul_mat(ctx0, draft_rows->w, x);
        res->t_logits_ids = draft_rows->ids;
        model.prec_policy.apply(res->t_logits, model.output);
        cb(res->t_logits, "result_output", -1);
        set_layer_backend(res->t_logits, n_layer);
        return;
    }
    if (const char * env = sampled ? getenv("LLAMA_MTP_VOCAB") : nullptr) {
        const int64_t n_rows = atoll(env)/256*256;
        if (n_rows > 0 && n_rows < model.output->ne[1]) {
            auto * part = ggml_view_2d(ctx0, model.output, model.output->ne[0], n_rows, model.output->nb[1], 0);
            res->t_logits = ggml_mul_mat(ctx0, part, x);
            model.prec_policy.apply(res->t_logits, model.output);
            // the scheduler does not see a view as a weight
            for (int i = 0; sched && i < ggml_backend_sched_get_n_backends(sched); ++i) {
                ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
                if (model.output->buffer && ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(model.output->buffer))) {
                    ggml_backend_sched_set_tensor_backend(sched, part, backend);
                    ggml_backend_sched_set_tensor_backend(sched, res->t_logits, backend);
                    break;
                }
            }
            cb(res->t_logits, "result_output", -1);
            return;
        }
    }
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

// [TAG_NEMOCHONK_SPLIT_PACK] smaller tensors between the devices, for batches of SPLIT_PACK_MIN_TOKENS or more. bits of LLAMA_SPLIT_PACK:
//   1: send the embeddings as the Q8_0 rows of the table, and convert them to F32 on the device of the first layer. same values
//   2: send the streams between two layers on different devices as F16 instead of F32. rounds them
static int split_pack_flags() {
    static const int flags = [] {
        const char * env = getenv("LLAMA_SPLIT_PACK");
        return env != nullptr ? atoi(env) : 0;
    }();
    return flags;
}

static constexpr int64_t SPLIT_PACK_MIN_TOKENS = 32;

void llama_model_nemochonk::graph::set_layer_backend(ggml_tensor * t, int il) {
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(backend) == model.dev_layer(il) && ggml_backend_supports_op(backend, t)) {
            ggml_backend_sched_set_tensor_backend(sched, t, backend);
            return;
        }
    }
}

// the rows of the embeddings on the device of layer il, or nullptr if they cannot be sent as Q8_0
ggml_tensor * llama_model_nemochonk::graph::build_embd_packed(ggml_tensor * tokens, int il) {
    ggml_tensor * table = model.tok_embd;
    const bool packed = (split_pack_flags() & 1) && n_tokens >= SPLIT_PACK_MIN_TOKENS && sched != nullptr &&
        ubatch.token && !ubatch.embd && !ubatch.embd_row && loras->empty() && hdmd == nullptr &&
        table->type == GGML_TYPE_Q8_0 && table->buffer != nullptr && ggml_backend_buffer_is_host(table->buffer) &&
        ggml_backend_dev_type(model.dev_layer(il)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    if (!packed) {
        return nullptr;
    }

    // the same memory as another type, a row of Q8_0 as I32 values
    auto view_as = [&](ggml_tensor * t, ggml_type type, int64_t ne0) {
        auto * v = ggml_view_2d(ctx0, t, t->ne[0], t->ne[1], t->nb[1], 0);
        v->type  = type;
        v->ne[0] = ne0;
        v->nb[0] = ggml_type_size(type);
        v->nb[1] = ggml_row_size(type, ne0);
        v->nb[2] = v->nb[1]*v->ne[1];
        v->nb[3] = v->nb[2];
        GGML_ASSERT(v->nb[1] == t->nb[1]);
        return v;
    };
    // in host memory, the table must not be copied to a device
    ggml_backend_t backend_cpu = ggml_backend_sched_get_backend(sched, ggml_backend_sched_get_n_backends(sched) - 1);
    auto * ids  = view_as(table, GGML_TYPE_I32, table->nb[1]/sizeof(int32_t));
    auto * rows = ggml_get_rows(ctx0, ids, tokens);
    auto * q8   = view_as(rows, table->type, n_embd);
    for (auto * t : { ids, rows, q8 }) {
        ggml_backend_sched_set_tensor_backend(sched, t, backend_cpu);
    }
    ggml_build_forward_order(gf, rows);

    auto * x = ggml_cast(ctx0, q8, GGML_TYPE_F32);
    set_layer_backend(x, il);
    return x;
}

ggml_tensor * llama_model_nemochonk::graph::build_embd() {
    auto input = std::make_unique<llm_graph_input_embd>(n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    auto * x = build_embd_packed(input->tokens, 0);
    if (x == nullptr) {
        return build_inp_embd(model.tok_embd);
    }
    cb(input->tokens, "inp_tokens", -1);
    ggml_set_input(input->tokens);
    res->t_inp_tokens = input->tokens;
    res->add_input(std::move(input));

    cb(x, "embd", -1);
    res->t_inp_embd = x;
    ggml_build_forward_expand(gf, x);
    return x;
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp, ggml_tensor * last_ids) {
    auto * x = build_embd();

    const int64_t n_stream = hparams.dsv4_hc_mult;
    int64_t n_rows = n_tokens;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    // LLAMA_HC_STEP=1: one node writes the update to the streams and reads them for the next sublayers, instead of 4 or 5 small nodes.
    // The reads are kept here by their weights until read() takes them. The results are the same bit for bit
    static const bool hc_step = getenv("LLAMA_HC_STEP") != nullptr && atoi(getenv("LLAMA_HC_STEP")) != 0;
    const bool use_hc_step = hc_step && loras->empty();
    std::map<const ggml_tensor *, ggml_tensor *> reads;
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        const auto it = reads.find(weights);
        auto * sum = it != reads.end() ? it->second : build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_rows), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update, ggml_tensor * read0, ggml_tensor * read1) {
        reads.clear();
        if (use_hc_step && streams->type == GGML_TYPE_F32 && ggml_is_contiguous(streams) && ggml_is_contiguous(update)) {
            const int64_t n = n_embd*n_rows;
            auto * step = ggml_hc_step(ctx0, streams, mix, weights, update, read0, read1);
            streams = ggml_view_2d(ctx0, step, n_stream, n, n_stream*sizeof(float), 0);
            if (read0) {
                reads[read0] = ggml_view_2d(ctx0, step, 1, n, sizeof(float), n_stream*n*sizeof(float));
            }
            if (read1) {
                reads[read1] = ggml_view_2d(ctx0, step, 1, n, sizeof(float), (n_stream + 1)*n*sizeof(float));
            }
            return;
        }
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_rows);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        if ((split_pack_flags() & 2) && n_tokens >= SPLIT_PACK_MIN_TOKENS && sched != nullptr && il > 0 && model.dev_layer(il) != model.dev_layer(il - 1)) {
            streams = ggml_cast(ctx0, streams, GGML_TYPE_F16);
            cb(streams, "l_out_pack", il - 1);
            set_layer_backend(streams, il - 1);
            streams = ggml_cast(ctx0, streams, GGML_TYPE_F32);
            cb(streams, "l_inp", il);
            set_layer_backend(streams, il);
        }
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        auto * ids = il == n_layer - 1 ? last_ids : nullptr;
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, ids, il);
        } else {
            cur = build_mqa(inp, cur, il);
            if (ids) {
                cur = ggml_get_rows(ctx0, cur, ids);
            }
        }
        if (ids) {
            n_rows = ids->ne[0];
            streams = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, streams, n_stream*n_embd, n_tokens), ids);
            streams = ggml_reshape_2d(ctx0, streams, n_stream, n_embd*n_rows);
            if (shortcut) {
                shortcut = ggml_get_rows(ctx0, shortcut, ids);
            }
        }
        // what the next layer reads, if it is on the same device: only the streams go to another one
        ggml_tensor * next[2] = { nullptr, nullptr };
        if (il + 1 == n_layer) {
            next[0] = model.dev_output() == model.dev_layer(il) ? model.hc_head_read : nullptr;
        } else if (model.dev_layer(il + 1) == model.dev_layer(il)) {
            next[0] = model.layers[il + 1].hc_attn_read;
            next[1] = model.layers[il + 1].hc_moe_read;
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur, l.ffn_norm ? l.hc_ffn_read : next[0], l.ffn_norm ? nullptr : next[1]);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur, next[0], next[1]);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = build_embd_packed(input->tokens, il);
    if (e == nullptr) {
        e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    }
    auto * h = input->h;
    // LLAMA_MTP_ROWS_F16=1: send the rows to the device of the layer as F16. rounds them, it can only change the drafts
    static const bool rows_f16 = [] {
        const char * env = getenv("LLAMA_MTP_ROWS_F16");
        return env != nullptr && atoi(env) != 0;
    }();
    ggml_backend_t h_backend = rows_f16 && input->h_rows && sched ? ggml_backend_sched_get_tensor_backend(sched, h) : nullptr;
    if (h_backend != nullptr && ggml_backend_get_device(h_backend) != model.dev_layer(il)) {
        h = ggml_cast(ctx0, h, GGML_TYPE_F16);
        ggml_backend_sched_set_tensor_backend(sched, h, h_backend);
        ggml_build_forward_expand(gf, h);
        h = ggml_cast(ctx0, h, GGML_TYPE_F32);
        cb(h, "mtp_h_f32", il);
        set_layer_backend(h, il);
    }
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    if (crop_before_nextn(ids)) {
        // this is the last layer: only the rows of the outputs need the experts, a prompt has none
        residual = ggml_get_rows(ctx0, residual, ids);
        x        = ggml_get_rows(ctx0, x,        ids);
    }
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    auto * mask = build_indexer_mask(inp, x, il);
    if (mask != nullptr && mask->type == GGML_TYPE_I32) {
        return build_attn_gather(inp, q, k, v, mask, il);
    }
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask);
}

// attention of each token over the cells in its row of the list, all of them visible, instead of over all the cells with a mask.
// The sums are in the order of the list, so the last bits are not those of build_attn()
ggml_tensor * llama_model_nemochonk::graph::build_attn_gather(
        llm_graph_input_mem_hybrid * inp, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * cells, int il) {
    auto * attn = inp->get_attn();
    const auto * cache = attn->mctx;
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, cache->cpy_v(ctx0, v, attn->get_v_idxs(), il));

    auto * mask = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, cells->ne[0]), 0.0f);
    auto * cur = ggml_flash_attn_ext_rows(ctx0,
            ggml_reshape_4d(ctx0, q, q->ne[0], 1, q->ne[1], n_tokens),
            ggml_permute(ctx0, cache->get_k(ctx0, il), 0, 2, 1, 3),
            ggml_permute(ctx0, cache->get_v(ctx0, il), 0, 2, 1, 3),
            mask, cells, 1.0f/sqrtf(n_embd_head_k), 0.0f, 0.0f);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    cb(cur, "kqv_out", il);
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], n_tokens);
    ggml_build_forward_expand(gf, cur);
    return build_lora_mm(model.layers[il].wo, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    // up to 3 columns MMVF reads BF16 with the result of F32, bit for bit; other kernels are faster with more
    const bool router_bf16 = l.ffn_gate_inp_bf16 != nullptr && ggml_nelements(routed) <= 3*routed->ne[0];
    auto * logits = build_lora_mm(router_bf16 ? l.ffn_gate_inp_bf16 : l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

// number of cells that each token sees, for the layers of the indexer. It replaces the KQ mask, that has a value for each cell and token
class llm_graph_input_n_visible : public llm_graph_input_i {
public:
    llm_graph_input_n_visible(const llama_kv_cache_context * mctx, uint32_t top_k) : mctx(mctx), top_k(top_k) {}

    // LLAMA_ATTN_GATHER=N: from N cells, the attention reads only the cells that the indexer selects. 0 = default, off.
    // All the tokens have to see enough cells to fill their selection
    bool use_gather(uint32_t n_first) const {
        static const uint32_t n_kv_min = [] {
            const char * env = getenv("LLAMA_ATTN_GATHER");
            return env != nullptr ? (uint32_t) std::max(0, atoi(env)) : 0;
        }();
        return n_kv_min > 0 && mctx->get_n_kv() >= n_kv_min && mctx->get_n_kv() > top_k && n_first + 1 >= top_k &&
            mctx->type_k() == GGML_TYPE_F16 && mctx->type_v() == GGML_TYPE_F16;
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (!n_visible->buffer) {
            return;
        }
        uint32_t n_first = 0;
        GGML_ASSERT(mctx->is_causal_prefix(*ubatch, n_first));
        std::vector<int32_t> data(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            data[i] = n_first + i + 1;
        }
        ggml_backend_tensor_set(n_visible, data.data(), 0, ggml_nbytes(n_visible));
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        uint32_t n_first = 0;
        return n_visible->ne[1] == params.ubatch.n_tokens && mctx->is_causal_prefix(params.ubatch, n_first) && use_gather(n_first) == gather;
    }

    ggml_tensor * n_visible = nullptr; // I32 [1, n_tokens]

    const llama_kv_cache_context * mctx;
    const uint32_t top_k;
    bool gather = false;
};

// LLAMA_MASK_PREFIX=0: always use the KQ mask
ggml_tensor * llama_model_nemochonk::graph::build_n_visible(llm_graph_input_mem_hybrid * inp) {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_MASK_PREFIX");
        return env == nullptr || atoi(env) != 0;
    }();
    const auto * attn = inp->get_attn();
    uint32_t n_first = 0;
    if (!enabled || !cparams.fused_top_k_mask || !cparams.flash_attn || !cparams.causal_attn || cparams.n_seq_max != 1 ||
            attn->self_attn_mask.rows != nullptr || !attn->mctx->is_causal_prefix(ubatch, n_first)) {
        return nullptr;
    }
    auto input = std::make_unique<llm_graph_input_n_visible>(attn->mctx, hparams.indexer_top_k);
    gather = input->gather = input->use_gather(n_first);
    input->n_visible = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
    ggml_set_input(input->n_visible);
    cb(input->n_visible, "inp_n_visible", -1);
    return static_cast<llm_graph_input_n_visible *>(res->add_input(std::move(input)))->n_visible;
}

// the KQ mask of the layer, nullptr for that of the input, or the list of cells of each token (I32) for build_attn_gather()
ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    if (n_visible != nullptr) {
        // the scores are F32 for all the cells: with parts of the batch, their buffer is not larger than the mask of the attention.
        // The kernels work with groups of 8 tokens, so the parts and the whole batch give the same bits
        constexpr int64_t part = 128;
        ggml_tensor * indices = nullptr;
        for (int64_t i = 0; i < tokens; ) {
            const int64_t n = tokens - i < part + 8 ? tokens - i : part;
            auto * q_part = ggml_view_4d(ctx0, q,         dim,   heads, n, 1, q->nb[1],         q->nb[2],         q->nb[3],         i*q->nb[2]);
            auto * w_part = ggml_view_4d(ctx0, weights,   heads, n,     1, 1, weights->nb[1],   weights->nb[2],   weights->nb[3],   i*weights->nb[1]);
            auto * m_part = ggml_view_2d(ctx0, n_visible, 1,     n,           n_visible->nb[1],                                     i*n_visible->nb[1]);
            auto * scores = ggml_lightning_indexer(ctx0, q_part, keys, w_part, m_part);
            cb(scores, "indexer_score", il);
            auto * top = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
            cb(top, "indexer_top_k", il);
            // in order, so that the parts use the same memory
            ggml_build_forward_expand(gf, top);
            indices = indices ? ggml_concat(ctx0, indices, top, 1) : top;
            i += n;
        }
        if (gather) {
            return indices;
        }
        auto * cur = ggml_top_k_mask_prefix(ctx0, n_visible, indices, cache->get_n_kv());
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});
        return cur;
    }

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

// LLAMA_GDN_JOIN=N: with up to N tokens, one MUL_MAT for weights that read the same input and are one after the other in memory.
// The results are the same bit for bit if the backend computes each row on its own, as MMVQ does. nullptr if they cannot be joined
ggml_tensor * llama_model_nemochonk::graph::build_joined(std::initializer_list<ggml_tensor *> weights, ggml_tensor * x) {
    static const int max_tokens = [] {
        const char * env = getenv("LLAMA_GDN_JOIN");
        return env != nullptr ? atoi(env) : 0;
    }();
    if (n_tokens > max_tokens || !loras->empty() || hdmd != nullptr) {
        return nullptr;
    }
    ggml_tensor * first = *weights.begin();
    int64_t n_rows = 0;
    for (const ggml_tensor * w : weights) {
        if (w->data == nullptr || w->buffer != first->buffer || w->type != GGML_TYPE_Q8_0 || w->ne[0] != first->ne[0] ||
                w->ne[2] != 1 || w->ne[3] != 1 || w->nb[1] != first->nb[1] || (char *) w->data != (char *) first->data + n_rows*first->nb[1]) {
            static bool warned = false;
            if (w->data != nullptr && !warned) {
                LLAMA_LOG_WARN("%s: LLAMA_GDN_JOIN: %s does not follow the weights before it, they are not joined\n", __func__, w->name);
                warned = true;
            }
            return nullptr;
        }
        n_rows += w->ne[1];
    }
    // not a view: a view cannot be bigger than its source
    auto * joined = ggml_new_tensor_2d(ctx0, first->type, first->ne[0], n_rows);
    joined->data   = first->data;
    joined->buffer = first->buffer;
    ggml_format_name(joined, "%s (joined)", first->name);
    auto * res = ggml_mul_mat(ctx0, joined, x);
    prec_policy.apply(res, first);
    return res;
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, ggml_tensor * ids, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    // rows of the joined result: q, k and v (the channels), gate, alpha, beta
    auto * joined = build_joined({ l.wq, l.wk, l.wv, l.wg, l.ssm_alpha, l.ssm_beta }, x);
    auto joined_rows = [&](int64_t offset, int64_t rows) {
        return ggml_view_2d(ctx0, joined, rows, n_tokens, joined->nb[1], offset*joined->nb[0]);
    };
    ggml_tensor * qkv;
    if (joined) {
        qkv = ggml_view_3d(ctx0, joined, channels, t, s, joined->nb[1], t*joined->nb[1], 0);
    } else {
        qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
        qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    }
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    // right after the store of the conv state, so that the backend can fuse them without graph_optimize (RPC)
    ggml_build_forward_expand(gf, mixed);

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, joined ? joined_rows(channels + v*h + h, h*r) : build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, joined ? joined_rows(channels + v*h, h) : build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    auto * gate = joined ? joined_rows(channels, v*h) : nullptr;
    if (ids) {
        out = ggml_get_rows(ctx0, out, ids);
        if (joined) {
            gate = ggml_get_rows(ctx0, gate, ids);
        } else {
            x = ggml_get_rows(ctx0, x, ids);
        }
    }
    if (!joined) {
        gate = build_lora_mm(l.wg, x);
    }
    const int64_t n_rows = out->ne[1];
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, gate));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_rows), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_rows), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
