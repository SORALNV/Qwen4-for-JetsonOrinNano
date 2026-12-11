// Optional CPU-only regression check against the vocabulary in the source GGUF.
#include "../orin_types.hpp"
#include "../tokenizer.hpp"
#include "llama.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: check-tokenizer MODEL.orin_dense MODEL.gguf WIKITEXT_TEST\n";
        return 1;
    }
    std::ifstream dense(argv[1], std::ios::binary);
    orin::OrinDenseHeader header{};
    if (!dense.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.magic != orin::ORIN_MAGIC) return 1;
    dense.seekg(header.vocab_offset);
    std::vector<uint8_t> buffer(header.vocab_bytes);
    orin::BpeTokenizer tokenizer;
    if (!dense.read(reinterpret_cast<char*>(buffer.data()), buffer.size()) ||
        !tokenizer.load_from_buffer(buffer.data(), buffer.size())) return 1;

    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto* model = llama_model_load_from_file(argv[2], params);
    if (!model) return 1;
    const auto* vocab = llama_model_get_vocab(model);
    std::ifstream corpus(argv[3], std::ios::binary);
    if (!corpus || corpus.peek() == std::ifstream::traits_type::eof()) return 1;
    std::vector<std::string> samples = {
        "", "we'LL, I'd, you're", " A \r\n\n  B  ", "def fn(x_42):\n\treturn x[::-2]",
        u8"価格は１２３円。東京で四季を楽しむ。", u8"й  कोड  عَرَبِيّ  é",
        u8"🙋🏽‍♀️ 👨‍👩‍👦  ✨", "<|im_start|>system\nexample<|im_end|>",
        std::string(16384, 'a'), std::string(32768, ' '), std::string(16384, '!'),
    };
    samples.emplace_back(std::istreambuf_iterator<char>(corpus), std::istreambuf_iterator<char>());
    int cases = 0;
    size_t total = 0;
    for (const auto& sample : samples) {
        for (bool special : {false, true}) {
            std::vector<llama_token> expected(sample.size() + 1);
            int count = llama_tokenize(vocab, sample.data(), sample.size(), expected.data(), expected.size(), false, special);
            if (count < 0) return 1;
            expected.resize(count);
            auto actual = tokenizer.encode(sample, special);
            auto diff = std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
            if (diff.first != actual.end() || diff.second != expected.end()) {
                std::cerr << "Case " << cases + 1 << " differs at token " << diff.first - actual.begin()
                          << " (Orin/llama lengths " << actual.size() << '/' << expected.size() << ")\n";
                return 1;
            }
            ++cases;
            total += count;
        }
    }
    llama_model_free(model);
    std::cout << cases << " token streams match, " << total << " token IDs compared\n";
}
