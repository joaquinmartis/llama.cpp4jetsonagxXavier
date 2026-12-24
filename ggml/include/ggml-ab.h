#pragma once

// [TAG_AB] A/B tests of environment variables without loading the weights again, only for benchmarks. Off by default, it needs
// `llama-server --ab-test` and `ggml-rpc-server --ab-test`. This header has the only variables that a client can change.
// All of them are read again after the contexts of the backends are created again.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct ggml_ab_var {
    const char * name;
    bool         rpc; // also used by the RPC server
};

inline constexpr ggml_ab_var GGML_AB_VARS[] = {
    // read for each operation
    { "GGML_CUDA_VOLTA_MXFP4_LOAD",           true  },
    { "GGML_CUDA_VOLTA_MXFP4_SHORT",          true  },
    { "GGML_CUDA_VOLTA_MMQ_FP16_TILES",       true  },
    { "GGML_CUDA_VOLTA_MMQ_FP16_TILES_UP",    true  },
    { "GGML_CUDA_VOLTA_MMQ_FP16_TILES_DOWN",  true  },
    { "GGML_CUDA_VOLTA_MMQ_FP16_END",         true  },
    { "GGML_CUDA_VOLTA_MMQ_FP16_ACT",         true  },
    { "GGML_CUDA_VOLTA_MMQ_FP16_MIN",         true  },
    { "GGML_CUDA_GDN_THREAD_COLS",            true  },
    { "GGML_CUDA_PAD_VEC4",                   true  },
    { "GGML_CUDA_XAVIER_Q8_0_ROUTES",         true  },
    { "GGML_CUDA_XAVIER_FATTN_MMA",           true  },
    { "GGML_CUDA_EXACT_COLS",                 true  },
    { "GGML_CUDA_VOLTA_MOE_TOKENS",           true  },
    // read by a new context
    { "GGML_CUDA_ASYNC_ENCODE",               true  },
    { "LLAMA_GRAPH_SLOTS",                    false },
    { "LLAMA_OUTPUT_SPLIT",                   false },
    { "LLAMA_RS_PLAIN",                       false },
    { "LLAMA_PROMPT_SPLIT",                   false },
    { "LLAMA_PROMPT_SPLIT_TAPER",             false },
    { "LLAMA_SPEC_MIN_ACCEPT",                false },
    { "LLAMA_MTP_PROMPT_ROWS",                false },
    { "LLAMA_MTP_PROMPT_STEP",                false },
    { "LLAMA_MTP_PROMPT_EARLY",               false },
    { "LLAMA_MTP_DEFER",                      false },
    { "LLAMA_MTP_VOCAB",                      false },
    { "LLAMA_MTP_DRAFT_ROWS",                 false },
    { "LLAMA_MTP_WINDOW",                     false },
    { "LLAMA_ATTN_GATHER",                    true  },
    { "LLAMA_MASK_PREFIX",                    false },
};

using ggml_ab_values = std::vector<std::pair<std::string, std::string>>;

// error message, empty if all names and values are valid
inline std::string ggml_ab_check(const ggml_ab_values & values, bool rpc) {
    for (const auto & [name, value] : values) {
        bool found = false;
        for (const auto & var : GGML_AB_VARS) {
            found = found || (name == var.name && (!rpc || var.rpc));
        }
        if (!found) {
            return "variable not allowed: " + name.substr(0, 64);
        }
        if (value.empty() || value.size() > 512 ||
                value.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,:;-") != std::string::npos) {
            return "bad value of " + name;
        }
    }
    return "";
}

// one NAME=value per line
inline std::string ggml_ab_to_text(const ggml_ab_values & values) {
    std::string text;
    for (const auto & [name, value] : values) {
        text += name + "=" + value + "\n";
    }
    return text;
}

inline bool ggml_ab_from_text(const std::string & text, ggml_ab_values & values) {
    for (size_t pos = 0; pos < text.size(); ) {
        const size_t end = text.find('\n', pos);
        const size_t eq  = text.find('=',  pos);
        if (end == std::string::npos || eq == std::string::npos || eq > end) {
            return false;
        }
        values.emplace_back(text.substr(pos, eq - pos), text.substr(eq + 1, end - eq - 1));
        pos = end + 1;
    }
    return true;
}

// the environment of this process. No other thread can use getenv() during a change
class ggml_ab_env {
public:
    ggml_ab_env() {
        for (const auto & var : GGML_AB_VARS) {
            if (const char * env = getenv(var.name)) {
                initial[var.name] = env;
            }
        }
    }

    // the variables that are not in `values` get the value that they had when the process started
    void set(const ggml_ab_values & values) const {
        auto next = initial;
        for (const auto & [name, value] : values) {
            next[name] = value;
        }
        for (const auto & var : GGML_AB_VARS) {
            const auto   it  = next.find(var.name);
            const char * env = getenv(var.name);
            if (it == next.end()) {
                if (env != nullptr) {
                    put(var.name, nullptr);
                }
            } else if (env == nullptr || it->second != env) {
                put(var.name, it->second.c_str());
            }
        }
    }

    // read back from the environment
    static ggml_ab_values get(bool rpc) {
        ggml_ab_values res;
        for (const auto & var : GGML_AB_VARS) {
            const char * env = getenv(var.name);
            if (env != nullptr && (!rpc || var.rpc)) {
                res.emplace_back(var.name, env);
            }
        }
        return res;
    }

private:
    static void put(const char * name, const char * value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
#endif
    }

    std::map<std::string, std::string> initial;
};

// counters of a process, to check that a change had an effect. "ggml_backend_ab_counts" of the CUDA backend
struct ggml_ab_counts {
    uint64_t captures      = 0; // CUDA graphs captured since the process started
    uint64_t live          = 0; // CUDA graphs that are captured now
    uint64_t gdn_cols      = 0; // operations with the kernel of GGML_CUDA_GDN_THREAD_COLS since the process started
};
using ggml_backend_ab_counts_t = void (*)(ggml_ab_counts * counts);

enum ggml_ab_status {
    GGML_AB_OK          = 0,
    GGML_AB_DISABLED    = 1, // the server was not started with --ab-test, or it is older
    GGML_AB_REJECTED    = 2, // name or value not allowed, nothing was changed
    GGML_AB_FAILED      = 3,
};

struct ggml_ab_rpc_info {
    int            status = GGML_AB_FAILED;
    ggml_ab_counts before; // of the RPC server
    ggml_ab_counts after;
    std::string    env;    // text of the variables of the RPC server
};

// "ggml_backend_rpc_ab" of the RPC backend. values == nullptr: only get the counters and the variables. The caller must have freed the
// contexts of the backend before a change, the buffers of the weights stay
using ggml_backend_rpc_ab_t = void (*)(const char * endpoint, const ggml_ab_values * values, ggml_ab_rpc_info * info);
