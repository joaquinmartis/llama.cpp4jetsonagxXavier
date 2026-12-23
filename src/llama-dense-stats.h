#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// Second moments of the inputs of the 2D Q8_0 tensors, for the conversion to Q6_P and Q5_P: diag(d) + F*F^T, F has r columns.
// Written by llama-dense-sens, read by the model loader (LLAMA_DENSE_STATS). Tensors with the same input share an entry.
// The matrices stay in the file, find() reads one at a time.
struct llama_dense_stats {
    struct input {
        uint32_t           n = 0;
        uint32_t           r = 0; // a multiple of 8
        std::vector<float> d; // [n]
        std::vector<float> f; // [n][r]
    };

    ~llama_dense_stats() {
        close();
    }

    llama_dense_stats() = default;
    llama_dense_stats(const llama_dense_stats &) = delete;
    llama_dense_stats & operator=(const llama_dense_stats &) = delete;

    void close() {
        if (fp != nullptr) {
            fclose(fp);
            fp = nullptr;
        }
        entries.clear();
        names.clear();
        last = UINT32_MAX;
    }

    // writing: create, add, finish. The names are of the entries in the order of add
    bool create(const char * path) {
        close();
        fp = fopen(path, "wb+");
        ok = fp != nullptr;
        const uint32_t head[4] = { 0, 0, 0, 0 };
        write(head, sizeof(head));
        return ok;
    }

    void add(const input & in) {
        const uint32_t nr[2] = { in.n, in.r };
        write(nr, sizeof(nr));
        entries.push_back({ in.n, in.r, ok ? (int64_t) ftello(fp) : 0 });
        write(in.d.data(), in.d.size()*sizeof(float));
        write(in.f.data(), in.f.size()*sizeof(float));
    }

    bool finish(const std::map<std::string, uint32_t> & all) {
        names = all;
        for (const auto & it : names) {
            const uint32_t v[2] = { it.second, (uint32_t) it.first.size() };
            write(v, sizeof(v));
            write(it.first.data(), v[1]);
        }
        const uint32_t head[4] = { MAGIC, 1, (uint32_t) entries.size(), (uint32_t) names.size() };
        ok = ok && fseeko(fp, 0, SEEK_SET) == 0;
        write(head, sizeof(head));
        return ok && fflush(fp) == 0;
    }

    bool open(const char * path) {
        close();
        fp = fopen(path, "rb");
        ok = fp != nullptr;
        uint32_t head[4] = { 0, 0, 0, 0 };
        read(head, sizeof(head));
        ok = ok && head[0] == MAGIC && head[1] == 1 && head[2] <= 65536 && head[3] <= 65536;
        for (uint32_t i = 0; ok && i < head[2]; i++) {
            uint32_t nr[2] = { 0, 0 };
            read(nr, sizeof(nr));
            ok = ok && nr[0] > 0 && nr[0] <= 1u << 20 && nr[1] <= 1024 && nr[1] % 8 == 0;
            if (ok) {
                entries.push_back({ nr[0], nr[1], (int64_t) ftello(fp) });
                ok = fseeko(fp, (off_t) nr[0]*(nr[1] + 1)*sizeof(float), SEEK_CUR) == 0;
            }
        }
        for (uint32_t i = 0; ok && i < head[3]; i++) {
            uint32_t v[2] = { 0, 0 };
            read(v, sizeof(v));
            ok = ok && v[0] < entries.size() && v[1] < 256;
            if (ok) {
                std::string name(v[1], '\0');
                read(&name[0], v[1]);
                names[name] = v[0];
            }
        }
        return ok;
    }

    bool has(const std::string & name, int64_t n) const {
        const auto it = names.find(name);
        return it != names.end() && entries[it->second].n == n;
    }

    // valid until the next call, null if there is no entry with this name and size. Not thread safe
    const input * find(const std::string & name, int64_t n) {
        if (!has(name, n)) {
            return nullptr;
        }
        const uint32_t i = names.at(name);
        if (i != last) {
            const entry & e = entries[i];
            cur.n = e.n;
            cur.r = e.r;
            cur.d.resize(e.n);
            cur.f.resize((size_t) e.n*e.r);
            ok = fseeko(fp, (off_t) e.offs, SEEK_SET) == 0;
            read(cur.d.data(), cur.d.size()*sizeof(float));
            read(cur.f.data(), cur.f.size()*sizeof(float));
            if (!ok) {
                throw std::runtime_error("llama_dense_stats: read error");
            }
            last = i;
        }
        return &cur;
    }

    size_t size() const { return entries.size(); }

private:
    static constexpr uint32_t MAGIC = 0x31545344;

    struct entry {
        uint32_t n;
        uint32_t r;
        int64_t  offs;
    };

    FILE * fp   = nullptr;
    bool   ok   = false;
    uint32_t last = UINT32_MAX;
    input    cur;
    std::vector<entry>              entries;
    std::map<std::string, uint32_t> names; // tensor -> entry

    void write(const void * data, size_t size) { ok = ok && (size == 0 || fwrite(data, size, 1, fp) == 1); }
    void read (void       * data, size_t size) { ok = ok && (size == 0 || fread (data, size, 1, fp) == 1); }
};

// ggml-quants.c
extern "C" {
GGML_API size_t ggml_quantize_qp_moments(enum ggml_type type, const float * src, void * dst, int64_t nrow, int64_t n_per_row,
        const float * d, const float * f, int r, int n_pass);
}
