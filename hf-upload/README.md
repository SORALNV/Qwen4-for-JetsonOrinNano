---
license: apache-2.0
base_model: Qwen4-35B-A3B
tags:
- jetson
- edge-ai
- moe
- quantization
- llama.cpp-compatible-weights
language:
- ja
- en
---

# Qwen4-Q4-for-JetsonOrinNano — compact requants of Qwen4-35B-A3B for the orin-qwen4 engine

Qwen4-35B-A3B (Q4_K_M GGUF) を Jetson Orin Nano Super 8 GB 向けエンジン
[orin-qwen4](https://github.com/SORALNV/Qwen4-for-JetsonOrinNano) 用に再パック・再量子化した
dense 重み 2 種です。エキスパート重み (MoE) は公式 Q4_K_M GGUF から
`orin-pack` で再生成でき、本リポジトリでは共有のため同梱していません。

Compact requants of Qwen4-35B-A3B (from the official Q4_K_M GGUF) for the
[orin-qwen4](https://github.com/SORALNV/Qwen4-for-JetsonOrinNano) engine on Jetson Orin Nano
Super 8 GB. Expert weights are regenerated from the official GGUF with
`orin-pack` and are not included.

## Files

| File | Size | 内容 |
|---|---:|---|
| `q4_compact.orin_dense` | 1.5 GB | dense 重み: 出力ヘッド Q6_K / その他 dense Q4 コード |
| `q4_compact_h4.orin_dense` | 1.4 GB | 上記に加え出力ヘッドも Q4_K に再量子化 (417→286 MB, デコード約 -2.6 ms/step) |

Both files use the `.orin_dense` wire format defined in `orin_types.hpp`
(engine commit `a117809` or later required).

## 使い方 / Usage

```bash
# 1. エンジンをビルド / Build the engine
git clone https://github.com/SORALNV/Qwen4-for-JetsonOrinNano && cd Qwen4-for-JetsonOrinNano
make

# 2. 公式 GGUF からエキスパート重みを再生成 / Regenerate expert weights
#    (Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf が必要)
./orin-pack Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf ~/models/qwen4-orin/q4km

# 3. dense ファイルを配置してエキスパートを共有 / Link the shared expert pack
cp q4_compact*.orin_dense ~/models/qwen4-orin/
ln -s q4km.orin_exp ~/models/qwen4-orin/q4_compact.orin_exp
ln -s q4km.orin_exp ~/models/qwen4-orin/q4_compact_h4.orin_exp

# 4. サーバー起動 / Run
MODEL=q4_compact_h4 bash bin/start-server.sh   # ctx 16384, port 8082
```

## 測定値 / Measurements (Jetson Orin Nano Super 8 GB, 16,384-token window)

| Engine / tier | Prefill | Decode | 15k NIAH wall |
|---|---:|---:|---:|
| Stock llama.cpp (official 1.1.1 CUDA, experts on CPU, KV q8_0) | 12–18 tok/s | 1.2–1.4 tok/s | 191 s |
| orin-qwen4 `q4km` (lossless repack) | 36–39 tok/s | 6.0–8.0 tok/s | 57 s |
| orin-qwen4 `q4_compact` | 41–43 tok/s | 4.5–10.5 tok/s | 56.5 s |
| orin-qwen4 `q4_compact_h4` | 同上 | + ~1 tok/s (head 6.58→4.00 ms/step) | 同上 |

品質 (stock llama.cpp 16K 参照対比の score-reference, PPL / greedy top-1 一致):

| Tier | PPL | vs llama.cpp |
|---|---:|---:|
| llama.cpp (reference) | 7.026 | — |
| `q4km` | 6.98–7.11 | ~93.7% greedy 一致 |
| `q4_compact` | 7.195–7.254 | ~86.9% greedy 一致 |
| `q4_compact_h4` | 7.28–7.37 | compact 比 +0.7–1% |

PPL の劣化はおよそ +2% (`q4_compact`) / +3% (`q4_compact_h4`)。長文検索
(NIAH) は全ティア・全長で 100%。実行ごとの分散は ±0.03–0.08。

## 制限 / Limitations

- 単一構成 (Orin Nano Super 8 GB, jetson_clocks locked) での測定値です。
  他のデバイスではエキスパートキャッシュの挙動が変わりデコード速度が大きく変動します。
- `.orin_dense` 形式はエンジンのレイアウトに依存します (header 44,952 B,
  engine commit `a117809`)。エンジン更新時は要確認。
- llama.cpp では読めません。専用エンジン (orin-qwen4 / orin-server) が必要です。

## License

Base model **Qwen4-35B-A3B**: apache-2.0。本リポジトリの派生物も同ライセンスで
提供します。再量子化は llama.cpp (MIT) の `quantize_row_q4_K_ref` /
`make_qkx2_quants` を移植した実装 (`orin_q6toq4.hpp`) を使用しています。
