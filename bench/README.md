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

# Original GGUF weight precision on the custom engine. The cache is auto-sized.
./orin-server -m "$PACK_DIR/q4km" --ctx 16384 --reserve-mb 850 \
  --effort off --host 127.0.0.1 --port 8082
```

```sh
# Set ENGINE=llama and URL=http://127.0.0.1:8081 for the upstream server.
ENGINE=orin
URL=http://127.0.0.1:8082
python3 bench/compare_chat.py --engine "$ENGINE" --url "$URL" --corpus "$CORPUS" --out chat.jsonl
python3 bench/compare_chat.py --suite retry --engine "$ENGINE" --url "$URL" --corpus "$CORPUS" --out retry.jsonl
python3 bench/compare_chat.py --suite retrieval --engine "$ENGINE" --url "$URL" --out retrieval.jsonl
```

- **Speed** uses three different English passages of 6,000 characters each, in corpus order, with a 128-token generation limit, temperature zero and thinking disabled. The READMEs report the median of three server-reported input and output rates and the median client wall time. Each summary starts with zero cached prompt tokens. The expert cache can retain weights between requests. Wall time includes tokenization and the complete response without model startup.
- **Short-answer accuracy** is a literal match after trimming and Unicode NFKC normalization on 12 public prompts covering arithmetic, Python, Japanese and structured records. A correct value wrapped in Markdown or an explanation fails this instruction-following check. Scores in the tables are counts out of 12.
- **Long-context retrieval** inserts five label/code pairs at different depths in a Japanese passage. The fixed fixture uses 304 paragraphs and seed `543383`. The scorer checks every label with its code. The first two long-context results in the READMEs are from the earlier run of this exact fixture. Their original records and the later retest have separate provenance in the results file.
- **Identical-prompt retries** use the same 1,400-character passage and question four times. Two greedy requests are followed by two sampled requests with `temperature=0.6` and `seed=42`. The Orin server reports time to first token (TTFT), cached tokens and answer text for each attempt. Run the suites in the order above to reproduce the initial cache conditions.

## Perplexity and next-token accuracy

```sh
"$LLAMA_BIN/llama-perplexity" -m "$GGUF" -f "$CORPUS" -c 512 -b 128 -ub 128 \
  --chunks 8 -ngl 99 --cpu-moe -lm mmap -fa on -ctk q8_0 -ctv q8_0 \
  --no-warmup --save-all-logits reference.bin
make score-reference
./score-reference "$PACK_DIR/q4km" reference.bin
./score-reference "$PACK_DIR/q4_compact" reference.bin
```

The reference file is about 1 GB. It contains the 4,096 GGUF token IDs and the packed reference log probabilities for eight independent 512-token windows. The custom scorer allocates a 16K context, resets state at each window, and scores targets 257 through 511 (zero-based) using their actual preceding tokens. There are 255 predictions per window, or 2,040 total. This measures next-token quality with up to 511 tokens of prior context. The retrieval run tests the longer context separately.

Each engine's PPL is `exp(mean negative log probability of the observed token)` from its own logits. `top1` counts predictions matching the observed next token. `ref_top1` uses the largest value in each packed upstream reference row, and `agree` counts predictions matching that reference choice. A tied maximum in a packed row resolves to the first token ID. The previous engine can be scored by building `bench/score_reference.cu` with its original engine sources at `7a4cebd`. The standalone CLI `--ppl` uses a different scoring protocol.

## Fixed-token decode speed

```sh
./score-reference "$PACK_DIR/q4_compact" reference.bin --time-decode
```

This exercises the ordinary greedy output head and forces the following input token to match the corpus. Each of four windows starts with 257 prefilled tokens and eight warm-up decode steps, followed by 128 timed steps. Both engine versions use 1,800 expert slots, the same compact weights and a 16K context. Two runs per version use the order *old, final, final, old*. The combined rate divides all 1,024 timed steps by their summed wall time. Experts may remain cached between windows within a process.

## Tokenizer parity

```sh
make check-tokenizer LLAMA_SRC=/path/to/llama.cpp LLAMA_LIBDIR="$LLAMA_BIN"
./check-tokenizer "$PACK_DIR/q4_compact.orin_dense" "$GGUF" "$CORPUS"
```

This CPU-only check compares token IDs with the upstream GGUF vocabulary. It covers the full corpus, Japanese, combining marks, emoji, code, whitespace, 16K-character runs, and chat control markers with special-token recognition both enabled and disabled.
