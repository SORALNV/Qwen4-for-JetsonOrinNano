# Reproducing the Jetson 16K comparison

The experiment uses one Orin Nano Super 8 GB in `MAXN_SUPER` with locked clocks, NVMe storage, L4T R39.2.2 and CUDA 13.2.86. Each server has one slot and a 16,384-token window. Stop other inference processes between runs. The measurements use the Qwen4-35B-A3B Q4_K_M GGUF and its packed Orin weights. The first GGUF shard has SHA-256 `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`.

`llama.cpp` is the CUDA Release build of the official `1.1.1` source. The older `b9752` build on the same device exits with `unknown model architecture: 'qwen4exp'`. The tables use the version that runs the model. [Upstream source](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0)

## Speed and chat quality

Set `LLAMA_BIN` to the upstream build's binary directory, `GGUF` to the first Q4_K_M shard, `PACK_DIR` to the Orin weights directory, and `CORPUS` to the UTF-8 WikiText-2 test file. The measured file is 1,256,449 bytes, contains literal `<unk>` tokens, and has SHA-256 `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0`.

The copy distributed with the PyTorch examples matches the measured file byte for byte. [WikiText-2 test file](https://github.com/pytorch/examples/blob/d5678bc8ac0cdd79dbd5e44d4130271018bcec4e/word_language_model/data/wikitext-2/test.txt)

```sh
CORPUS=wiki.test.tokens
curl -fL https://raw.githubusercontent.com/pytorch/examples/d5678bc8ac0cdd79dbd5e44d4130271018bcec4e/word_language_model/data/wikitext-2/test.txt -o "$CORPUS"
sha256sum "$CORPUS"
```

Use the server command for the configuration under test. Run the client commands below from a second terminal. The model needs the GGUF files to stay at their packed locations.

```sh
# Upstream llama.cpp, with dense layers on GPU and MoE experts on CPU.
"$LLAMA_BIN/llama-server" -m "$GGUF" -c 16384 -ngl 99 --cpu-moe -lm mmap \
  -fa on -ctk q8_0 -ctv q8_0 --reasoning off --parallel 1 --perf \
  --host 127.0.0.1 --port 8081

# Custom engine. Use the same 1,800 expert slots for both compact versions.
./orin-server -m "$PACK_DIR/q4_compact" --ctx 16384 --reserve-mb 850 \
  --slots 1800 --effort off --host 127.0.0.1 --port 8082

# Original GGUF weight precision on the custom engine. Leave room for the larger dense arena.
./orin-server -m "$PACK_DIR/q4km" --ctx 16384 --reserve-mb 850 \
  --slots 1400 --effort off --host 127.0.0.1 --port 8082
```

```sh
# Set ENGINE=llama and URL=http://127.0.0.1:8081 for the upstream server.
ENGINE=orin
URL=http://127.0.0.1:8082
python3 bench/compare_chat.py --engine "$ENGINE" --url "$URL" --corpus "$CORPUS" --out chat.jsonl
python3 bench/compare_chat.py --suite retry --engine "$ENGINE" --url "$URL" --corpus "$CORPUS" --out retry.jsonl
python3 bench/compare_chat.py --suite retrieval --engine "$ENGINE" --url "$URL" --out retrieval.jsonl
```

- **Speed** uses three different English passages of 6,000 characters each, in corpus order, with a 128-token generation limit, temperature zero and thinking disabled. This optional summary workload has variable output length. The fixed-token comparison below uses forced input IDs. Each summary starts with zero cached prompt tokens. The expert cache can retain weights between requests. Wall time includes tokenization and the complete response without model startup.
- **Short-answer accuracy** is a literal match after trimming and Unicode NFKC normalization on 12 public prompts covering arithmetic, Python, Japanese and structured records. A correct value wrapped in Markdown or an explanation fails this instruction-following check. Scores in the tables are counts out of 12.
- **Long-context retrieval** inserts five label/code pairs at different depths in a Japanese passage. The fixed fixture uses 304 paragraphs and seed `543383`. The scorer checks every label with its code. See [the NIAH results](niah/RESULTS.md) for per-case scores.
- **Identical-prompt retries** use the same 1,400-character passage and question four times. Two greedy requests are followed by two sampled requests with `temperature=0.6` and `seed=42`. The Orin server reports time to first token (TTFT), cached tokens and answer text for each attempt. Run the suites in the order above to reproduce the initial cache conditions.

## Perplexity and next-token accuracy

The serving context stays at **16,384** for the upstream reference, every Orin score, and all timed runs. The 512-token excerpts below select which targets to score. They do not set the size of the KV cache.

```sh
make llama-reference LLAMA_SRC=/path/to/llama.cpp LLAMA_LIBDIR="$LLAMA_BIN"
make score-reference
./llama-reference "$GGUF" "$CORPUS" reference.bin
./score-reference "$PACK_DIR/q4km" reference.bin --slots 1400
./score-reference "$PACK_DIR/q4_compact" reference.bin --slots 1800
./score-reference "$PACK_DIR/q4_compact_h4" reference.bin --slots 1800
```

[llama-reference](llama_reference.cpp) links directly to the unmodified 1.1.1 libraries. It uses the GGUF tokenizer, explicit mmap loading with CPU MoE overrides, dense GPU offload, Flash Attention, Q8_0 K and V, six CPU threads and one sequence. It checks the allocated context at runtime. The upstream perplexity CLI normally ties the allocated context to the excerpt length, so we use the library client to evaluate independent excerpts at 16K.

The file follows the upstream `--save-all-logits` format. It contains the first 4,096 input IDs followed by about 1 GB of packed reference rows. Both engines reset recurrent and attention state at each of eight 512-token boundaries. Each scores targets 257 through 511 (zero-based) using the actual preceding tokens, giving 2,040 predictions. The library client processes 128 tokens per batch. Orin prefills 257 tokens, then forces the subsequent inputs one at a time. Long-context retrieval is tested separately.

Each engine computes PPL as `exp(mean negative log probability of the observed token)` from its own uncompressed logits. `top1` counts correct next tokens. `ref_top1` uses the largest value in each packed upstream row. `agree` counts predictions matching that reference choice, including choices where both engines were wrong. Ties in a packed row resolve to the smallest ID. The standalone Orin CLI `--ppl` uses a different scoring protocol.

## Fixed-token speed

```sh
./llama-reference "$GGUF" reference.bin --time-decode
./score-reference "$PACK_DIR/q4km" reference.bin --time-decode --slots 1400
./score-reference "$PACK_DIR/q4_compact" reference.bin --time-decode --slots 1800
./score-reference "$PACK_DIR/q4_compact_h4" reference.bin --time-decode --slots 1800
```

Both clients read the **same IDs from the same validated file**. Each of the first four excerpts starts with a timed 257-token prefill without a sampled output. Eight untimed greedy steps precede 128 timed steps with greedy selection. We discard each generated token and feed the next corpus ID. Each pass measures 1,028 input tokens and 512 decode steps. Model loading, state resets, tokenization, file reads and the eight warm-up steps are outside the timers. Expert weights may stay cached between excerpts in a process. For each rate, divide the total timed token count by the sum of elapsed seconds. Averaging the per-excerpt rates would overweight faster excerpts.

## Fixed chat fixtures

```sh
python3 bench/niah/gen_tests.py --reference --out bench/niah/tests.jsonl
sha256sum bench/niah/tests.jsonl
python3 bench/niah/run_suite.py --url "$URL" --tests bench/niah/tests.jsonl \
    --engine both --out niah.jsonl
python3 bench/compare_chat.py --url "$URL" --engine "$ENGINE" --suite short --out short.jsonl
```

The offline fixture SHA-256 is `326d16fe9142c9b8f58ce4f0b2527755b874d815da13ad684cb7f964aea57bf2`. Use `--engine both` on **each** server to include the legacy llama-only 15K tag. The test client disables thinking explicitly. For upstream timing diagnostics also pass `--llama-log /path/to/llama-server.log`. The 15K result uses the last of the 11 cases and checks all five label/code pairs. It contributes once to the retrieval totals. An exact count scores 1, an error of one scores 0.5, and any larger error scores 0. The essay has a 640-token limit and no numeric quality score. The short suite runs only the 12 scored prompts from the chat suite, with no summaries.

## Tokenizer parity

```sh
make check-tokenizer LLAMA_SRC=/path/to/llama.cpp LLAMA_LIBDIR="$LLAMA_BIN"
./check-tokenizer "$PACK_DIR/q4_compact.orin_dense" "$GGUF" "$CORPUS"
```

This CPU-only check compares token IDs with the upstream GGUF vocabulary. It covers the full corpus, Japanese, combining marks, emoji, code, whitespace, 16K-character runs, and chat control markers with special-token recognition both enabled and disabled.
