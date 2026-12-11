# Qwen4-for-JetsonOrinNano（`orin-qwen4`）— 日本語README

[English](README.md) | 日本語

**Jetson Orin Nano Super 8GB** 上で **Qwen4-35B-A3B**（ハイブリッドMoE）を、実用的な
コーディングエージェント速度で動かすための専用CUDA推論エンジン。同一デバイス・同一の
8GBユニファイドメモリで、llama.cppは約1.5〜3 tok/s程度にとどまるところを大幅に上回ります。

| 構成（同一デバイス・同一8GBユニファイドメモリ） | 生成速度 | 備考 |
|---|---:|---|
| llama.cpp、Q4_K_M GGUF、専門家はCPU/NVMe | ~1.5-3 tok/s | 無劣化の重み |
| **orin-qwen4、`q4km` ティア** | ~11.2 tok/s | Q4_K_Mの無劣化リパック |
| **orin-qwen4、`q4_compact`（通常運用）** | ~16.0 tok/s | 密層のみQ8→Q4/Q6に再量子化 |
| orin-qwen4、`expQ3` ティア | ~19.6 tok/s | 専門家を3bitに再量子化 |
| orin-qwen4、`expQ2` ティア | ~26.5 tok/s | 専門家を2bitに再量子化 |

通常運用ティアの品質コスト（内蔵パープレキシティ測定モード、wikitext-2 test・4,096トークン・同一エンジン）:

| ティア | PPL | 基準比 |
|---|---:|---:|
| q4km（基準） | 5.127 | — |
| q4_compact | 5.207 | +1.5% |
| expQ3 | 5.472 | +6.7% |
| expQ2 | 6.043 | +17.9% |

長文文脈の前後比較（同一プロンプト・針検索/カウント/長文生成、詳細は
[bench/niah/RESULTS.md](bench/niah/RESULTS.md)）: 検索精度は4k〜12k・全深度で劣化なし。
この比較で独自エンジンは12,288トークンに設定していました。現在の既定値は16,384です。
8k以上の数え上げ課題では両構成とも誤答しました。この比較での速度は入力処理が約1.5倍、生成が約4〜5倍です。

すべての数値は1台のJetson Orin Nano Super 8GB（jetson_clocks固定）での実測で、
実行ごとに数パーセントのばらつきがあります。

## なぜ速いか

- **NVMe専門家ストリーミング + GPU常駐LRU専門家キャッシュ。** 10,240個のMoE専門家テンソルは
  8GBに載らないため、NVMe上でmmapし、ホットな専門家だけを空きメモリに応じたサイズの
  GPUキャッシュへ昇格させる
- **CUDAグラフ**による1トークン生成ステップの高速化（グラフキャプチャ安全なバッチ処理）
- **融合/自作カーネル**: compact量子フォーマット・RMSNorm/SiLU/gated演算・ヘッドargmax・
  サンプリング。decodeはcuBLASに依存しない
- **厳密トークン再play付きプレフィックスキャッシュ**（OpenAI互換サーバー）:
  コーディングエージェントの反復リクエストは新しい接尾辞だけをprefillする
- **リクエスト単位のメトリクス**（`GET /metrics`: TTFT、prefill/生成 tok/s、キャッシュヒット率）
- **Piコーディングエージェント統合**（`bin/pi-orin.sh`、ステータスバー拡張）:
  ローカルエージェントをdecode約9 tok/s・ウォームTTFT 2〜5秒で提供

## 必要環境

- Jetson Orin（sm_87。Orin Nano Super 8GBで動作確認）、`/usr/local/cuda` のCUDAツールキット
  （それ以外はMakefileの`NVCC`を変更）
- C++17対応のg++
- NVMe SSD（強く推奨。低ティアでは専門家ストリーミングがI/O律速になるため）
- Qwen4-35B-A3BのGGUF（Q4_K_M分割ファイル可。パッカーはマルチシャード対応）

## ビルド

```bash
make            # orin-pack, orin-q2k-convert, orin-qwen4, orin-server
```

## モデル変換

```bash
# 1. GGUFをエンジン独自の .orin_dense / .orin_exp フォーマットへリパック
./orin-pack Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf ~/models/qwen4-orin/q4km

# 2.（任意）ターボティアを生成（専門家 Q4_K -> Q2_K）
./orin-q2k-convert ~/models/qwen4-orin/q4km.orin_exp \
                   ~/models/qwen4-orin/expQ2.orin_exp \
                   ~/models/qwen4-orin/q4km.orin_dense \
                   ~/models/qwen4-orin/expQ2.orin_dense
```

中間ティア（`expQ3`、`q4_compact`）は開発中の一回きり変換スクリプトで生成したもので、
ワイヤーフォーマット（密層Q4/Q6コード、専門家Q3/Q2コード）は `orin_types.hpp` と
`kernels_quant.cu` に定義があります。`orin-q2k-convert` と同じCLIでのパッケージ化は
ロードマップ参照（Issue #1）。

## 実行

```bash
# ワンショット生成
./orin-qwen4 -m ~/models/qwen4-orin/q4_compact -p "日本の技術について解説してください" \
    -n 128 --ctx 16384 --reserve-mb 700 --profile

# OpenAI互換サーバー（コーディングエージェント用）
bin/start-server.sh                      # デフォルト: q4_compact, ctx 16384, port 8082
MODEL=q4km CTX=8192 bin/start-server.sh   # 環境変数で上書き

# 品質ゲート: 生テキストコーパスでパープレキシティ
./orin-qwen4 -m ~/models/qwen4-orin/q4_compact --ppl corpus.raw --ppl-tokens 4096
```

サーバーエンドポイント: `POST /v1/chat/completions`（ストリーミング対応）、
`GET /health`、`GET /metrics`、`GET /v1/models`。思考レベル（`off | low | high`）は
リクエストごとにマップされます。

## 長文評価ハーネス

`bench/niah/` に針検索（needle-in-a-haystack）型ハーネスがあります（複数針検索・
カウント・長文生成を4k/8k/12k/15kで、orin-qwen4とllama.cppに同一プロンプトを投げて
前後比較）。結果は [bench/niah/RESULTS.md](bench/niah/RESULTS.md)。

```bash
python3 bench/niah/gen_tests.py  --url http://127.0.0.1:8082 --out tests.jsonl
python3 bench/niah/run_suite.py --url http://127.0.0.1:8082 --tests tests.jsonl \
    --out results_orin.jsonl --engine orin
```

## リポジトリ構成

```
engine.cu            コアエンジン: レイヤー、MoEディスパッチ、グラフ、プレフィックスキャッシュ
kernels_quant.cu     compactフォーマットの逆量子化/行列ベクトルカーネル
kernels_ops.cu       RMSNorm / SiLU / gated / ヘッドカーネル
expert_cache.cpp     NVMeストリーミング付きLRU GPU専門家キャッシュ
main.cu              CLI（生成、プロファイリング、--ppl、--dump-ref）
server.cu            OpenAI互換HTTPサーバー（mini_json.hpp, qwen4_chat.hpp）
orin_packer.cpp      GGUF -> .orin_dense / .orin_exp コンバータ
orin_q2k_convert.cpp expQ2/Q3ティア用の専門家/密層再量子化ツール
bin/                 サーバー起動/停止 + Piエージェント起動スクリプト
pi-config/           Piコーディングエージェントのプロバイダ/モデル設定
pi-extensions/       Piステータスバー拡張（t/s, TTFT, ctx）
bench/niah/          長文評価ハーネス
```

## ライセンス

MIT — [LICENSE](LICENSE) 参照。

## 免責事項

本エンジンは1つのデバイスプロファイル（Orin Nano 8GB、sm_87、ユニファイドメモリ）に
最適化されており、デバイス固有のトレードオフ（コンテキスト窓、量子化ティア、
専門家キャッシュサイズ）を含みます。上記の数値は1台の実機に基づくもので、
データセンターGPUでは代表値になりません。
