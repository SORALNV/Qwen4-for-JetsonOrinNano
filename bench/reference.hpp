#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace reference {
constexpr int context = 16384;
constexpr int vocab = 248320;
constexpr int timing_windows = 4, warmup = 8, steps = 128;

// llama-perplexity --save-all-logits stores all IDs first, then one packed
// log-probability row per prediction. Leave the stream on the first row.
struct Input {
    std::ifstream file;
    int window, chunks;
    std::vector<int32_t> ids;
    static constexpr int row_words = 4 + ((vocab + 1) / 2) * 2;

    explicit Input(const char * path) : file(path, std::ios::binary) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        char magic[8];
        int32_t shape[3];
        file.read(magic, sizeof(magic));
        file.read(reinterpret_cast<char *>(shape), sizeof(shape));
        window = shape[0];
        chunks = shape[2];
        if (std::memcmp(magic, "_logits_", 8) || window < 4 || window > context ||
            shape[1] != vocab || chunks < 1) {
            throw std::runtime_error("Incompatible Qwen4 reference header");
        }

        const int predictions = window - window / 2 - 1;
        const int64_t per_chunk = int64_t(window) * sizeof(int32_t)
                                + int64_t(predictions) * row_words * sizeof(uint16_t);
        file.seekg(0, std::ios::end);
        if (file.tellg() != 20 + per_chunk * chunks) {
            throw std::runtime_error("Incomplete reference or unexpected row layout");
        }
        file.seekg(20);
        ids.resize(size_t(chunks) * window);
        file.read(reinterpret_cast<char *>(ids.data()), ids.size() * sizeof(ids[0]));
        for (int32_t id : ids) {
            if (id < 0 || id >= vocab) throw std::runtime_error("Token outside model vocabulary");
        }
    }

    int decode_prefix() const {
        const int prefix = window / 2 + 1;
        if (prefix + warmup + steps > window) throw std::runtime_error("Decode timing needs a longer window");
        return prefix;
    }
};
} // namespace reference
