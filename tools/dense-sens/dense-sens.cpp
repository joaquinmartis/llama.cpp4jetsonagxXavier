// Measures how much the output of a model changes when groups of its Q8_0 matrices become Q6_P or Q5_P, with one load of the model.
// Both types fit in Q8_0 without any error (d*(v + z/2) = d/2*(2*v + z)), so the tool writes the rounded weights over the Q8_0 ones.
//
//   llama-dense-sens -m model.gguf [--rpc ...] -c 2048 -b 512 -ub 512 -np 1 < variants
//
// Each line of the input is "name rule;rule;...", rule = regex=type[:mode], the first match is used. type: q8_0, q6_p, q5_p.
//   mode: rN = round with the N main directions of the inputs (N multiple of 8), w = only with their diagonal
//   q8_0:piso moves 1 of each 20 values by 1: a change that is too small to matter, gives the floor of the measurement
// "name = " alone is the original model. The lines are run as they arrive, so the input can be a pipe that stays open.
//
// DS_TEXTO=file      records "<class> <bytes>\n<text>\n". Even records are measured, odd ones give the moments
// DS_BLOQUES=N       blocks of 2048 tokens to measure (24)
// DS_CALIB=N         blocks for the moments (48), 1 of each 4 is kept apart to know the real error, 0 = none
// DS_STATS=file      the moments: read if the file exists, else written, with file.val. For LLAMA_DENSE_STATS
// DS_RANGO=R         directions that are kept (128)
// DS_PASADAS=N       reads the blocks for the moments N times, with 1/N of the inputs each time: less memory (3)
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-dense-stats.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// llama-model.h
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

static const int N_BLOCK = 2048;
static const int N_UB    = 512;
static const int N_TOP   = 1024;

static int env_int(const char * name, int def) {
    const char * env = getenv(name);
    return env ? atoi(env) : def;
}

static void parallel(int n, const std::function<void(int)> & fn) {
    const int n_threads = std::min<int>(n, std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::atomic<int> next { 0 };
    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; t++) {
        threads.emplace_back([&] {
            for (int i; (i = next++) < n; ) {
                fn(i);
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
}

//
// moments of the inputs
//

// eigenvalues of a symmetric matrix (in e), the rows of v are the vectors: tridiagonal form and QL with implicit shifts
static void eigen(int n, std::vector<double> & v, std::vector<double> & e) {
    std::vector<double> o(n, 0.0); // off the diagonal
    e.assign(n, 0.0);
    std::vector<double> q(n*n, 0.0); // rows are vectors
    for (int i = 0; i < n; i++) {
        q[i*n + i] = 1.0;
    }
    std::vector<double> u(n), w(n);
    for (int k = 0; k < n - 2; k++) {
        double s = 0.0;
        for (int i = k + 1; i < n; i++) {
            u[i] = v[k*n + i];
            s += u[i]*u[i];
        }
        const double norm = std::sqrt(s);
        if (norm == 0.0) {
            continue;
        }
        const double alpha = u[k + 1] > 0 ? -norm : norm;
        const double h     = s - u[k + 1]*alpha; // |u|^2/2
        u[k + 1] -= alpha;
        double uw = 0.0;
        for (int i = k + 1; i < n; i++) {
            double t = 0.0;
            for (int l = k + 1; l < n; l++) {
                t += v[i*n + l]*u[l];
            }
            w[i] = t/h;
            uw  += w[i]*u[i];
        }
        for (int i = k + 1; i < n; i++) {
            w[i] -= 0.5*uw/h*u[i];
        }
        for (int i = k + 1; i < n; i++) {
            for (int l = k + 1; l < n; l++) {
                v[i*n + l] -= u[i]*w[l] + w[i]*u[l];
            }
        }
        v[k*n + k + 1] = v[(k + 1)*n + k] = alpha;
        std::fill(w.begin(), w.end(), 0.0);
        for (int i = k + 1; i < n; i++) {
            for (int l = 0; l < n; l++) {
                w[l] += u[i]*q[i*n + l];
            }
        }
        for (int i = k + 1; i < n; i++) {
            for (int l = 0; l < n; l++) {
                q[i*n + l] -= u[i]/h*w[l];
            }
        }
    }
    double scale = 0.0;
    for (int i = 0; i < n; i++) {
        e[i]  = v[i*n + i];
        o[i]  = i + 1 < n ? v[i*n + i + 1] : 0.0;
        scale = std::max(scale, std::fabs(e[i]) + std::fabs(o[i]));
    }
    for (int l = 0; l < n; l++) {
        for (int iter = 0; iter < 60; iter++) {
            int m = l;
            while (m < n - 1 && std::fabs(o[m]) > 1e-15*scale) {
                m++;
            }
            if (m == l) {
                break;
            }
            double g = (e[l + 1] - e[l])/(2.0*o[l]);
            double t = std::hypot(g, 1.0);
            g = e[m] - e[l] + o[l]/(g + (g >= 0 ? t : -t));
            double c = 1.0, s = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; i--) {
                double f = s*o[i];
                const double b = c*o[i];
                t = std::hypot(f, g);
                o[i + 1] = t;
                if (t == 0.0) {
                    e[i + 1] -= p;
                    o[m] = 0.0;
                    break;
                }
                s = f/t;
                c = g/t;
                g = e[i + 1] - p;
                t = (e[i] - g)*s + 2.0*c*b;
                p = s*t;
                e[i + 1] = g + p;
                g = c*t - b;
                for (int k = 0; k < n; k++) {
                    f = q[(i + 1)*n + k];
                    q[(i + 1)*n + k] = s*q[i*n + k] + c*f;
                    q[i*n + k]       = c*q[i*n + k] - s*f;
                }
            }
            if (t == 0.0 && i >= l) {
                continue;
            }
            e[l] -= p;
            o[l]  = g;
            o[m]  = 0.0;
        }
    }
    v = std::move(q);
}

// keeps the main directions of a stream of rows (truncated SVD of the kept ones and the new ones) and the energy of each column
struct sketch {
    int                 n = 0;
    int                 r = 0;
    int                 n_rows = 0; // in b
    int64_t             n_seen = 0;
    std::vector<float>  b; // [2*r][n]
    std::vector<double> h; // [n]
    std::vector<float>  val; // rows of the blocks that are kept apart, [n_val][n]

    void compress() {
        const int m = n_rows;
        if (m == 0) {
            return;
        }
        std::vector<double> g(m*m), e;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j <= i; j++) {
                float s[16] = { 0 };
                const float * x = &b[(size_t) i*n];
                const float * y = &b[(size_t) j*n];
                for (int k = 0; k < n; k += 16) {
                    for (int l = 0; l < 16; l++) {
                        s[l] += x[k + l]*y[k + l];
                    }
                }
                g[i*m + j] = g[j*m + i] = std::accumulate(s, s + 16, 0.0);
            }
        }
        eigen(m, g, e);
        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int x, int y) { return e[x] > e[y]; });
        const int keep = std::min(m, r);
        std::vector<float> c((size_t) keep*n, 0.0f);
        for (int i = 0; i < keep; i++) {
            for (int j = 0; j < m; j++) {
                const float w = (float) g[order[i]*m + j];
                for (int k = 0; k < n; k++) {
                    c[(size_t) i*n + k] += w*b[(size_t) j*n + k];
                }
            }
        }
        std::copy(c.begin(), c.end(), b.begin());
        n_rows = keep;
    }

    void add(const float * x) {
        if (n_rows == 2*r) {
            compress();
        }
        std::copy(x, x + n, &b[(size_t) n_rows*n]);
        for (int k = 0; k < n; k++) {
            h[k] += (double) x[k]*x[k];
        }
        n_rows++;
        n_seen++;
    }

    llama_dense_stats::input finish() {
        compress();
        llama_dense_stats::input res;
        res.n = n;
        res.r = r;
        res.d.resize(n);
        res.f.assign((size_t) n*r, 0.0f);
        // half of the energy of the directions goes to the diagonal: the ones of these texts are not the ones of the others
        const double scale = 1.0/std::max<int64_t>(1, n_seen);
        for (int k = 0; k < n; k++) {
            double s = 0.0;
            for (int i = 0; i < n_rows; i++) {
                const float x = b[(size_t) i*n + k];
                res.f[(size_t) k*r + i] = x*(float) std::sqrt(0.5*scale);
                s += 0.5*x*x;
            }
            res.d[k] = (float) (std::max(0.0, h[k] - s)*scale);
        }
        return res;
    }
};

struct collector {
    bool active = false;
    int  n_rows = 64; // of each batch and input
    int  pass   = 0;  // the inputs with number % n_pass == pass are read
    int  n_pass = 1;
    std::map<uint32_t, uint32_t> entry; // sketch -> entry of the file
    bool apart  = false; // to val
    int  r      = 128;
    std::map<const ggml_tensor *, std::string> weights;  // the Q8_0 matrices of the model
    std::map<std::string, int>  input_of;                // weight -> sketch
    std::map<int, std::string>  reader;                  // the weight whose input feeds the sketch
    std::map<const ggml_tensor *, int> batch_inputs;     // of the current batch
    std::vector<std::unique_ptr<sketch>> sketches;
    std::vector<std::pair<int, std::vector<float>>> pending;

    bool eval(ggml_tensor * t, bool ask) {
        if (!active || t->op != GGML_OP_MUL_MAT) {
            return false;
        }
        const auto it = weights.find(t->src[0]);
        if (it == weights.end() || t->src[1]->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * x = t->src[1];
        if (ask) {
            auto known = input_of.find(it->second);
            if (known == input_of.end()) {
                auto same = batch_inputs.find(x);
                if (same == batch_inputs.end()) {
                    auto s = std::make_unique<sketch>();
                    s->n = (int) x->ne[0];
                    s->r = r;
                    same = batch_inputs.emplace(x, (int) sketches.size()).first;
                    reader[(int) sketches.size()] = it->second;
                    sketches.push_back(std::move(s));
                }
                known = input_of.emplace(it->second, same->second).first;
            }
            return known->second % n_pass == pass && reader[known->second] == it->second;
        }
        if (reader[input_of[it->second]] != it->second || !ggml_is_contiguous(x)) {
            return true;
        }
        std::vector<float> data(ggml_nelements(x));
        ggml_backend_tensor_get(x, data.data(), 0, ggml_nbytes(x));
        pending.emplace_back(input_of[it->second], std::move(data));
        if (pending.size() >= 16) {
            flush();
        }
        return true;
    }

    void flush() {
        // an input is at most once in a batch, and flush runs at the end of each one
        parallel((int) pending.size(), [&](int i) {
            sketch & s = *sketches[pending[i].first];
            const auto & data = pending[i].second;
            const int rows = (int) (data.size()/s.n);
            const int take = std::min(rows, n_rows);
            if (s.h.empty()) {
                s.b.resize((size_t) 2*r*s.n);
                s.h.resize(s.n);
            }
            for (int k = 0; k < take; k++) {
                const float * x = &data[(size_t) ((2*k + 1)*rows/(2*take))*s.n];
                if (apart) {
                    s.val.insert(s.val.end(), x, x + s.n);
                } else {
                    s.add(x);
                }
            }
        });
        pending.clear();
    }

    // writes the inputs of this pass. val: the same thing with the rows that are kept apart, without a diagonal
    void finish(llama_dense_stats & stats, llama_dense_stats & val) {
        for (int i = pass; i < (int) sketches.size(); i += n_pass) {
            sketch & s = *sketches[i];
            const auto in = s.finish();
            // the energy in the main directions is what the rounding can cancel out
            double sum = std::accumulate(in.d.begin(), in.d.end(), 0.0);
            std::vector<double> e(in.r);
            for (uint32_t k = 0; k < in.n; k++) {
                for (uint32_t q = 0; q < in.r; q++) {
                    e[q] += (double) in.f[(size_t) k*in.r + q]*in.f[(size_t) k*in.r + q];
                }
            }
            sum += std::accumulate(e.begin(), e.end(), 0.0);
            printf("# energia %s n=%u filas=%lld: 1 %.3f, 8 %.3f, %u %.3f\n", reader[i].c_str(), in.n, (long long) s.n_seen,
                    2.0*e[0]/sum, 2.0*std::accumulate(e.begin(), e.begin() + 8, 0.0)/sum, in.r, 2.0*std::accumulate(e.begin(), e.end(), 0.0)/sum);
            entry[i] = (uint32_t) stats.size();
            stats.add(in);

            llama_dense_stats::input v;
            const size_t rows = s.val.size()/s.n;
            v.n = s.n;
            v.r = (uint32_t) (rows + 7)/8*8;
            v.d.assign(s.n, 0.0f);
            v.f.assign((size_t) v.n*v.r, 0.0f);
            for (size_t row = 0; row < rows; row++) {
                for (int k = 0; k < s.n; k++) {
                    v.f[(size_t) k*v.r + row] = s.val[row*s.n + k]/std::sqrt((float) rows);
                }
            }
            val.add(v);
            s.b = {}; s.h = {}; s.val = {};
        }
    }
};

static bool collector_eval(ggml_tensor * t, bool ask, void * user_data) {
    return ((collector *) user_data)->eval(t, ask);
}

//
// weights
//

struct out_error {
    double plain = 0.0; // of the output with the nearest values, as a part of its energy
    double value = 0.0; // with this mode
};

struct dense {
    std::string   name;
    ggml_tensor * tensor = nullptr;
    size_t        offs   = 0; // in the file
    std::string   now    = "q8_0";
    out_error     err;
};

static const int QP_BLOCK = 256;

// writes a tensor as spec = type[:mode], returns the error of its output with the inputs that were kept apart
static bool set_weights(const char * path, const dense & t, const std::string & spec, llama_dense_stats & stats, llama_dense_stats & val, out_error & err) {
    const size_t      colon = spec.find(':');
    const std::string tname = spec.substr(0, colon);
    const std::string mode  = colon == std::string::npos ? "" : spec.substr(colon + 1);
    const ggml_type   type  = tname == "q6_p" ? GGML_TYPE_Q6_P : tname == "q5_p" ? GGML_TYPE_Q5_P : GGML_TYPE_Q8_0;
    if (type == GGML_TYPE_Q8_0 ? tname != "q8_0" || (mode != "" && mode != "piso") : mode != "" && mode != "w" && (mode[0] != 'r' || atoi(&mode[1]) % 8 != 0)) {
        fprintf(stderr, "tipo o modo desconocido: %s\n", spec.c_str());
        return false;
    }
    const int64_t n     = t.tensor->ne[0];
    const int64_t nrows = t.tensor->ne[1];
    const size_t  rs8   = ggml_row_size(GGML_TYPE_Q8_0, n);
    if (type != GGML_TYPE_Q8_0 && n % QP_BLOCK != 0) {
        return true; // keeps its type, like the loader
    }

    const llama_dense_stats::input * in = stats.find(t.name, n);
    const llama_dense_stats::input * iv = val.find(t.name, n);
    llama_dense_stats::input use; // with the directions of this mode
    if (in != nullptr && (mode == "w" || mode[0] == 'r')) { // without moments: the nearest values, like the loader
        const uint32_t r = mode == "w" ? 0 : std::min<uint32_t>(in->r, atoi(&mode[1]));
        use.n = in->n;
        use.r = r;
        use.d = in->d;
        use.f.resize((size_t) n*r + 1);
        for (int64_t k = 0; k < n; k++) {
            for (uint32_t i = 0; i < in->r; i++) {
                const float x = in->f[k*in->r + i];
                if (i < r) {
                    use.f[k*r + i] = x;
                } else {
                    use.d[k] += x*x;
                }
            }
        }
    }

    FILE * fp = fopen(path, "rb");
    if (fp == nullptr || fseeko(fp, (off_t) t.offs, SEEK_SET) != 0) {
        return false;
    }
    const int64_t rows_task = std::max<int64_t>(1, (1 << 18)/n);
    const int64_t rows_max  = rows_task*64;
    std::vector<uint8_t> buf(rows_max*rs8);
    std::mutex mutex;
    double e_plain = 0.0, e_mode = 0.0, e_all = 0.0;
    const auto to_float = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;

    for (int64_t r0 = 0; r0 < nrows; r0 += rows_max) {
        const int64_t nr = std::min(rows_max, nrows - r0);
        if (fread(buf.data(), rs8, nr, fp) != (size_t) nr) {
            fclose(fp);
            return false;
        }
        parallel((int) ((nr + rows_task - 1)/rows_task), [&](int task) {
            const int64_t i0 = task*rows_task;
            const int64_t m  = std::min(rows_task, nr - i0);
            uint8_t * q8 = &buf[i0*rs8];
            if (type == GGML_TYPE_Q8_0) {
                if (mode == "piso") {
                    uint32_t rnd = (uint32_t) (r0 + i0)*2654435761u + 12345u;
                    for (int64_t b = 0; b < m*n/32; b++) {
                        int8_t * v = (int8_t *) q8 + b*34 + 2;
                        for (int j = 0; j < 32; j++) {
                            rnd = rnd*1664525u + 1013904223u;
                            if ((rnd >> 8) % 20 == 0) {
                                v[j] += v[j] > 0 ? -1 : 1;
                            }
                        }
                    }
                }
                return;
            }
            const size_t rs = ggml_row_size(type, n);
            std::vector<float>   x(m*n), y(m*n);
            std::vector<uint8_t> q(m*rs);
            to_float(q8, x.data(), m*n);
            // the error of the output of some rows
            const auto energy = [&](const float * w, const float * w0) {
                double sum = 0.0;
                std::vector<double> c(iv->r);
                for (int64_t row = 0; row < m; row += 16) {
                    std::fill(c.begin(), c.end(), 0.0);
                    for (int64_t k = 0; k < n; k++) {
                        const float e = w[row*n + k] - (w0 ? w0[row*n + k] : 0.0f);
                        for (uint32_t i = 0; i < iv->r; i++) {
                            c[i] += (double) iv->f[k*iv->r + i]*e;
                        }
                    }
                    for (double v : c) {
                        sum += v*v;
                    }
                }
                return sum;
            };
            const auto to_y = ggml_get_type_traits(type)->to_float;
            double e0 = 0.0, e1 = 0.0, ea = 0.0;
            if (iv != nullptr) {
                ggml_quantize_chunk(type, x.data(), q.data(), 0, m, n, nullptr);
                to_y(q.data(), y.data(), m*n);
                e0 = e1 = energy(y.data(), x.data());
                ea = energy(x.data(), nullptr);
            }
            if (use.n != 0) {
                ggml_quantize_qp_moments(type, x.data(), q.data(), m, n, use.d.data(), use.f.data(), (int) use.r, 3);
            } else if (iv == nullptr) {
                ggml_quantize_chunk(type, x.data(), q.data(), 0, m, n, nullptr);
            }
            to_y(q.data(), y.data(), m*n);
            if (use.n != 0 && iv != nullptr) {
                e1 = energy(y.data(), x.data());
            }
            // d*(v + z/2) as Q8_0: the scale is half of a step
            const size_t bs = ggml_type_size(type);
            for (int64_t b = 0; b < m*n/QP_BLOCK; b++) {
                uint16_t dz[QP_BLOCK/32];
                memcpy(dz, &q[b*bs], sizeof(dz));
                for (int g = 0; g < QP_BLOCK/32; g++) {
                    const uint32_t bits = ((uint32_t) dz[g] & 0xFFC0)*4096u + (97u << 23);
                    float d;
                    memcpy(&d, &bits, sizeof(d));
                    d *= type == GGML_TYPE_Q6_P ? 2.0f : 4.0f; // half of a step
                    uint8_t * out = q8 + (b*(QP_BLOCK/32) + g)*34;
                    const ggml_fp16_t h = ggml_fp32_to_fp16(d);
                    const float d8 = ggml_fp16_to_fp32(h);
                    memcpy(out, &h, sizeof(h));
                    for (int j = 0; j < 32; j++) {
                        const float v = d8 > 0 ? y[b*QP_BLOCK + g*32 + j]/d8 : 0.0f;
                        out[2 + j] = (uint8_t) (int8_t) std::max(-127.0f, std::min(127.0f, std::round(v)));
                    }
                }
            }
            std::lock_guard<std::mutex> lock(mutex);
            e_plain += e0;
            e_mode  += e1;
            e_all   += ea;
        });
        ggml_backend_tensor_set(t.tensor, buf.data(), r0*rs8, nr*rs8);
    }
    fclose(fp);
    if (e_all > 0.0) {
        err.plain = e_plain/e_all;
        err.value = e_mode/e_all;
    }
    return true;
}

//
// measurement
//

struct position {
    std::vector<int32_t> ids; // the most probable tokens of the original model
    std::vector<float>   lp;
    float                rest = 0.0f; // probability of the others
    float                nll  = 0.0f;
};

struct block {
    std::string              cls;
    std::vector<llama_token> tokens;
};

struct measure {
    double kl  = 0.0;
    double nll = 0.0; // minus the one of the original model
    int    top = 0;
    int    n   = 0;
};

static bool decode_block(llama_context * ctx, llama_batch & batch, const block & bl, const std::function<void(int, const float *)> & fn,
        const std::function<void()> & after = [] {}) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int s = 0; s < N_BLOCK; s += N_UB) {
        batch.n_tokens = N_UB;
        std::vector<int> pos;
        for (int i = 0; i < N_UB; i++) {
            batch.token[i]     = bl.tokens[s + i];
            batch.pos[i]       = s + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = i % 8 == 7 && i > 7; // 63 outputs
            if (batch.logits[i]) {
                pos.push_back(i);
            }
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode fallo\n");
            return false;
        }
        const float * l = llama_get_logits(ctx);
        parallel((int) pos.size(), [&](int i) { fn(s + pos[i], l + (size_t) i*nv); });
        after();
    }
    return true;
}

static double log_sum(const float * l, int nv, int & top) {
    top = 0;
    for (int v = 1; v < nv; v++) {
        if (l[v] > l[top]) {
            top = v;
        }
    }
    double sum = 0.0;
    for (int v = 0; v < nv; v++) {
        sum += std::exp(l[v] - l[top]);
    }
    return l[top] + std::log(sum);
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    if (getenv("LLAMA_DENSE_TYPE") != nullptr || getenv("DS_TEXTO") == nullptr) {
        fprintf(stderr, "falta DS_TEXTO, o sobra LLAMA_DENSE_TYPE: el modelo se carga en Q8_0\n");
        return 1;
    }
    collector col;
    col.r = std::max(8, env_int("DS_RANGO", 128)/8*8);
    params.n_outputs_max         = 63;
    params.n_outputs_max_per_seq = 63;
    params.cb_eval               = collector_eval;
    params.cb_eval_user_data     = &col;
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        return 2;
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // the Q8_0 matrices, the ones that LLAMA_DENSE_TYPE would convert
    std::vector<dense> tensors;
    {
        gguf_context * gguf = gguf_init_from_file(params.model.path.c_str(), { true, nullptr });
        if (gguf == nullptr) {
            return 2;
        }
        for (const auto & it : llama_internal_get_tensor_map(model)) {
            ggml_tensor * t  = it.second;
            const int64_t id = gguf_find_tensor(gguf, it.first.c_str());
            if (t->type != GGML_TYPE_Q8_0 || ggml_n_dims(t) != 2 || it.first.compare(0, 10, "token_embd") == 0 || id < 0) {
                continue;
            }
            dense d;
            d.name   = it.first;
            d.tensor = t;
            d.offs   = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id);
            col.weights[t] = d.name;
            tensors.push_back(d);
        }
        gguf_free(gguf);
    }

    std::vector<block> eval, calib;
    {
        const int n_eval  = env_int("DS_BLOQUES", 24);
        const int n_calib = env_int("DS_CALIB", 48);
        std::ifstream f(getenv("DS_TEXTO"), std::ios::binary);
        std::vector<block> all;
        block  b;
        size_t nb;
        while (f >> b.cls >> nb) {
            f.get();
            std::string text(nb, '\0');
            f.read(&text[0], nb);
            b.tokens = common_tokenize(ctx, text, true);
            if ((int) b.tokens.size() > N_BLOCK) {
                all.push_back(b);
            }
        }
        // the same number of blocks of each class
        for (int part = 0; part < 2; part++) {
            std::vector<block> & out = part == 0 ? eval : calib;
            const int want = part == 0 ? n_eval : n_calib;
            std::map<std::string, std::vector<const block *>> cls;
            for (size_t i = part; i < all.size(); i += 2) {
                cls[all[i].cls].push_back(&all[i]);
            }
            for (size_t i = 0; (int) out.size() < want && i < all.size(); i++) {
                for (const auto & c : cls) {
                    if (i < c.second.size() && (int) out.size() < want) {
                        out.push_back(*c.second[i]);
                    }
                }
            }
        }
    }
    fprintf(stderr, "matrices Q8_0: %zu, bloques: %zu para medir, %zu para los momentos\n", tensors.size(), eval.size(), calib.size());

    llama_batch batch = llama_batch_init(N_UB, 0, 1);

    llama_dense_stats stats, val;
    const std::string path_stats = getenv("DS_STATS") ? getenv("DS_STATS") : "";
    if (path_stats.empty()) {
        fprintf(stderr, "sin DS_STATS: solo los modos sin momentos\n");
    } else if (stats.open(path_stats.c_str()) && val.open((path_stats + ".val").c_str())) {
        fprintf(stderr, "momentos leidos: %zu entradas\n", stats.size());
    } else if (!calib.empty()) {
        const std::string tmp = path_stats + ".tmp"; // an unfinished file is not used by the next run
        if (!stats.create(tmp.c_str()) || !val.create((path_stats + ".val").c_str())) {
            fprintf(stderr, "no se pudo crear %s\n", tmp.c_str());
            return 3;
        }
        const int64_t t0 = ggml_time_us();
        const size_t  n_val = std::max<size_t>(1, calib.size()/4);
        col.n_pass = std::max(1, env_int("DS_PASADAS", 3));
        for (col.pass = 0; col.pass < col.n_pass; col.pass++) {
            for (size_t ib = 0; ib < calib.size(); ib++) {
                col.apart  = ib % 4 == 3;
                col.n_rows = col.apart ? std::max<int>(1, 64/(N_BLOCK/N_UB)/(int) n_val) : 64;
                col.active = true;
                if (!decode_block(ctx, batch, calib[ib], [](int, const float *) {}, [&] { col.flush(); col.batch_inputs.clear(); })) {
                    return 3;
                }
                col.active = false;
            }
            col.finish(stats, val);
            fprintf(stderr, "momentos: pasada %d de %d, %.0f s\n", col.pass + 1, col.n_pass, (ggml_time_us() - t0)/1e6);
        }
        std::map<std::string, uint32_t> names;
        for (const auto & it : col.input_of) {
            names[it.first] = col.entry.at(it.second);
        }
        if (!stats.finish(names) || !val.finish(names) || rename(tmp.c_str(), path_stats.c_str()) != 0) {
            fprintf(stderr, "no se pudo escribir %s\n", path_stats.c_str());
            return 3;
        }
    }
    fflush(stdout);

    // the original model
    std::vector<std::vector<position>> base(eval.size());
    for (size_t k = 0; k < eval.size(); k++) {
        base[k].resize(N_BLOCK);
        if (!decode_block(ctx, batch, eval[k], [&](int pos, const float * l) {
            position & p = base[k][pos];
            int top;
            const double z = log_sum(l, nv, top);
            std::vector<int32_t> ids(nv);
            std::iota(ids.begin(), ids.end(), 0);
            const int m = std::min(N_TOP, nv);
            std::partial_sort(ids.begin(), ids.begin() + m, ids.end(), [&](int x, int y) { return l[x] != l[y] ? l[x] > l[y] : x < y; });
            p.ids.assign(ids.begin(), ids.begin() + m);
            double sum = 0.0;
            for (int32_t id : p.ids) {
                p.lp.push_back((float) (l[id] - z));
                sum += std::exp(l[id] - z);
            }
            p.rest = (float) std::max(0.0, 1.0 - sum);
            p.nll  = (float) (z - l[eval[k].tokens[pos + 1]]);
        })) {
            return 3;
        }
    }

    printf("nombre\tKL\tee\tdNLL\tee\tmismo_top\tKL_por_clase\terror_salida\tcontra_redondeo\tMB_q6\tMB_q5\ts\n");
    fflush(stdout);
    for (std::string line; std::getline(std::cin, line); ) {
        std::istringstream is(line);
        std::string name, list;
        if (!(is >> name) || name[0] == '#') {
            continue;
        }
        is >> list;
        const int64_t t0 = ggml_time_us();
        std::vector<std::pair<std::regex, std::string>> rules;
        bool ok = true;
        std::istringstream rl(list == "=" ? "" : list);
        for (std::string rule; std::getline(rl, rule, ';'); ) {
            const size_t eq = rule.rfind('=');
            try {
                if (eq == std::string::npos) {
                    ok = false;
                    break;
                }
                rules.emplace_back(std::regex(rule.substr(0, eq)), rule.substr(eq + 1));
            } catch (const std::regex_error &) {
                ok = false;
                break;
            }
        }
        double mb6 = 0.0, mb5 = 0.0, e_plain = 0.0, e_mode = 0.0;
        for (auto & t : tensors) {
            std::string spec = "q8_0";
            for (const auto & rule : rules) {
                if (std::regex_search(t.name, rule.first)) {
                    spec = rule.second;
                    break;
                }
            }
            if (ok && spec != t.now) {
                t.err = {};
                ok = set_weights(params.model.path.c_str(), t, spec, stats, val, t.err);
                t.now = spec;
            }
            const double mb = ggml_nbytes(t.tensor)/1e6;
            mb6     += spec.compare(0, 4, "q6_p") == 0 ? mb : 0.0;
            mb5     += spec.compare(0, 4, "q5_p") == 0 ? mb : 0.0;
            e_plain += t.err.plain;
            e_mode  += t.err.value;
        }
        if (!ok) {
            printf("%s\tERROR\n", name.c_str());
            fflush(stdout);
            for (auto & t : tensors) {
                t.now = "?"; // written again by the next line
            }
            continue;
        }
        std::vector<measure> res(eval.size());
        for (size_t k = 0; ok && k < eval.size(); k++) {
            std::mutex mutex;
            ok = decode_block(ctx, batch, eval[k], [&](int pos, const float * l) {
                const position & p = base[k][pos];
                int top;
                const double z = log_sum(l, nv, top);
                double kl = 0.0, sum = 0.0;
                for (size_t i = 0; i < p.ids.size(); i++) {
                    const double lq = l[p.ids[i]] - z;
                    kl  += std::exp((double) p.lp[i])*(p.lp[i] - lq);
                    sum += std::exp(lq);
                }
                if (p.rest > 1e-9f) {
                    kl += p.rest*std::log(p.rest/std::max(1e-12, 1.0 - sum));
                }
                std::lock_guard<std::mutex> lock(mutex);
                res[k].kl  += kl;
                res[k].nll += (z - l[eval[k].tokens[pos + 1]]) - p.nll;
                res[k].top += top == p.ids[0];
                res[k].n++;
            });
        }
        if (!ok) {
            return 3;
        }
        // the blocks are the independent samples
        measure tot;
        std::map<std::string, measure> cls;
        for (size_t k = 0; k < eval.size(); k++) {
            for (measure * m : { &tot, &cls[eval[k].cls] }) {
                m->kl += res[k].kl; m->nll += res[k].nll; m->top += res[k].top; m->n += res[k].n;
            }
        }
        double v_kl = 0.0, v_nll = 0.0;
        for (const auto & m : res) {
            v_kl  += std::pow(m.kl  - tot.kl /tot.n*m.n, 2);
            v_nll += std::pow(m.nll - tot.nll/tot.n*m.n, 2);
        }
        const double f = std::sqrt((double) res.size()/std::max<size_t>(1, res.size() - 1))/tot.n;
        printf("%s\t%.6f\t%.6f\t%+.6f\t%.6f\t%.4f\t", name.c_str(), tot.kl/tot.n, f*std::sqrt(v_kl), tot.nll/tot.n, f*std::sqrt(v_nll), (double) tot.top/tot.n);
        for (const auto & c : cls) {
            printf("%s:%.6f ", c.first.c_str(), c.second.kl/c.second.n);
        }
        printf("\t%.3e\t%.3f\t%.0f\t%.0f\t%.0f\n", e_mode, e_plain > 0.0 ? e_mode/e_plain : 1.0, mb6, mb5, (ggml_time_us() - t0)/1e6);
        fflush(stdout);
    }
    llama_batch_free(batch);
    return 0;
}
