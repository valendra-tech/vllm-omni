// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Single-owner llama.cpp b13335 adapter. No filenames or prompts from the wire.
#include "ggml-backend.h"
#include "llama.h"
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Decoder {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    int position = 0;
    std::string mode;

    ~Decoder() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    void reset() {
        llama_memory_clear(llama_get_memory(ctx), true);
        position = 0;
    }

    void push(llama_token *tokens, float *embeddings, int count) {
        std::vector<llama_pos> positions(4 * count);
        for (int axis = 0; axis < 3; ++axis) {
            auto first = positions.begin() + axis * count;
            std::iota(first, first + count, position);
        }
        llama_batch batch{};
        batch.n_tokens = count;
        batch.token = tokens;
        batch.embd = embeddings;
        batch.pos = positions.data();
        if (llama_decode(ctx, batch)) throw std::runtime_error("decode");
        position += count;
    }

    void prompt(const std::string &text) {
        std::vector<llama_token> ids(512);
        int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, true);
        if (n <= 0) throw std::runtime_error("tokenize");
        push(ids.data(), nullptr, n);
    }
};
}  // namespace

extern "C" Decoder *sherry_open(const char *file, const char *libs) {
    try {
        ggml_backend_load_all_from_path(libs);
        llama_backend_init();
        auto d = std::make_unique<Decoder>();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        d->model = llama_model_load_from_file(file, mp);
        if (!d->model || llama_model_n_embd_inp(d->model) != 2048) return nullptr;
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = 5;
        d->ctx = llama_init_from_model(d->model, cp);
        if (!d->ctx) return nullptr;
        d->vocab = llama_model_get_vocab(d->model);
        return d.release();
    } catch (...) { return nullptr; }
}

extern "C" void sherry_close(Decoder *d) { delete d; }
extern "C" void sherry_reset(Decoder *d) { d->reset(); }

// A null piece checks cancellation even while reasoning. Only final text leaves this process.
extern "C" int sherry_reply(Decoder *d, float *data, int rows, const char *effort,
                            const char *instruction, int (*send)(const char *, int)) {
    if (rows < 1 || rows > 512) return -1;
    try {
        std::string mode(effort);
        const int budget = mode == "off" ? 128 : (mode == "low" ? 512 : 1536);
        if (d->position + rows + budget + 600 >= 4096 || d->mode != mode) d->reset();
        if (!d->position) {
            d->mode = mode;
            d->prompt("<|im_start|>system\nReasoning effort is set to " + mode + ".<|im_end|>\n");
        }
        d->prompt(std::string("<|im_start|>user\n") + instruction + "\n");
        d->push(nullptr, data, rows);
        bool hidden = mode != "off";
        d->prompt(hidden ? "<|im_end|>\n<|im_start|>assistant\n<think>" :
                           "<|im_end|>\n<|im_start|>assistant\n<think></think>");
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            llama_sampler_init_greedy(), llama_sampler_free);
        std::string buffer;
        for (int i = 0; i < budget; ++i) {
            if (!send(nullptr, 0)) { d->reset(); return 1; }
            auto token = llama_sampler_sample(sampler.get(), d->ctx, -1);
            if (llama_vocab_is_eog(d->vocab, token)) break;
            char piece[4096];
            int n = llama_token_to_piece(d->vocab, token, piece, sizeof(piece), 0, true);
            if (n < 0) throw std::runtime_error("piece");
            d->push(&token, nullptr, 1);
            buffer.append(piece, n);
            if (hidden) {
                auto close = buffer.find("</think>");
                if (close == std::string::npos) continue;
                hidden = false;
                buffer.erase(0, close + 8);
            }
            if (!buffer.empty() && !send(buffer.data(), buffer.size())) { d->reset(); return 1; }
            buffer.clear();
        }
        if (hidden) { d->reset(); return -2; }
        d->prompt("<|im_end|>\n");
        return 0;
    } catch (...) {
        d->reset();
        return -1;
    }
}
