# Qwen4-for-JetsonOrinNano（`orin-qwen4`）— 日本語README

[English](README.md) | 日本語

**Jetson Orin Nano Super 8GB** 上で **Qwen4-35B-A3B**（ハイブリッドMoE）を、
16,384トークンのコンテキスト窓を維持したまま実用的なコーディングエージェント速度で
動かすための専用CUDA推論エンジン。同一デバイスで、素のllama.cppは生成1.2〜1.4 tok/s
にとどまります。

llama.cppからの開発経緯、各最適化の理由、ベンチマークの選定・採点方法は
[開発・評価の総括](docs/DEVELOPMENT_HISTORY.ja.md)を参照してください。

## 素のllama.cppとの速度・精度比較

同一デバイス・同一重み（Q4_K_M由来）・同一16,384トークン窓・排他使用・思考オフ・温度0。
測定方法の全文は [bench/README.md](bench/README.md)（英語）。

**速度**

| 構成 | 入力処理 | 生成 | 6,000文字×3の要約（所要時間中央値） |
|---|---:|---:|---:|
| 素のllama.cpp（公式1.1.1 CUDAビルド、専門家CPU/mmap、KV q8_0） | 12.1〜17.7 tok/s | 1.20〜1.42 tok/s | 191.0秒 |
| **orin-qwen4 `q4km`**（無劣化リパック） | 36.1〜38.6 tok/s | 5.96〜8.03 tok/s | 57.1秒 |
| **orin-qwen4 `q4_compact`（通常運用）** | 40.8〜43.1 tok/s | 4.5〜10.5 tok/s（決定論的固定トークン計測: 8.78） | 56.5秒 |

入力処理約2.4倍・生成約5〜7倍・所要時間3.4倍改善。16K窓（専門家キャッシュ1,800スロット）
では生成速度は専門家キャッシュのヒット状況で変動し、同一トークン列での固定計測
（1,024ステップ）では今回のビルドが8.78 tok/s（前ビルド8.15）。同一プロンプトの再送信は
バイト単位で同一の回答を返し、ウォームTTFTはほぼ0秒（厳密トークン再play付き
プレフィックスキャッシュ）。

**精度** — llama.cppがwikitext-2から実際に読む同一トークン列で採点
（次トークン予測2,040箇所、各最大511トークンの先行文脈）:

| 構成 | PPL | 次トークンtop-1正解率 | llama.cppとの貪欲一致率 |
|---|---:|---:|---:|
| 素のllama.cpp（参照） | 7.026 | 57.6% | — |
| orin-qwen4 `q4km` | 6.98〜7.11 | 57.6〜58.2% | 93.7% |
| orin-qwen4 `q4_compact` | 7.254 | 57.6% | 86.9% |

無劣化ティアは測定誤差内でllama.cppと一致（top-1カウント同一、貪欲選択の93.7%が同一）。
通常運用の`q4_compact`は高速化の代償としてPPL約2%。その他の品質ゲート:

- **トークナイザー一致**: 24種の文字列（コーパス全体・日本語・絵文字・コード・連続空白）
  626,296トークンIDが上流GGUF語彙とビット一致（`make check-tokenizer`）
- **長文検索**: 16K窓で15,201トークン（`q4_compact`）・14,813トークン（`q4km`）の
  針5本をそれぞれ全問正解。12k以下の全長・全深度でllama.cppと独自エンジンが
  両方100%（[bench/niah/RESULTS.md](bench/niah/RESULTS.md)）
- **短答12問**（リテラル一致の厳密採点）: 素のllama.cpp 4/12、orin `q4km` 5/12、
  orin `q4_compact` 6/12 — 実行間ノイズの範囲。厳密採点はMarkdown装飾も減点するため、
  装飾を無視するとどの構成も5〜7点上がります

すべての数値は1台のJetson Orin Nano Super 8GB（jetson_clocks固定）での実測で、
実行ごとに数パーセントのばらつきがあります。

### ワークロード別ティア比較（2026年12月13日）

各ティアで同じエンジンバイナリとサーバー設定（`EFFORT=off`、コンテキスト16,384、貪欲デコード、思考無効）を使用しました。品質は公式llama.cppの16K参照ロジットを基準に、wikitext-2の2,040箇所を `score-reference` で比較しています。

| ティア | PPL（16K参照） | 貪欲選択一致率 | コーディング（10課題 / 30アサーション） | Agent JSON呼び出し（6課題） | 日本語: 中国語専用文字混入 / 空出力（8問） |
|---|---:|---:|---:|---:|---:|
| `q4km` | **7.067** | **94.1%** | 9 / 29 | 5 / 6 | 0 / 0 |
| `q4_compact` | 7.232 | 87.0% | 9 / 29 | **6 / 6** | 0 / 0 |
| `q4_compact_h4` | 7.292 | 85.2% | 9 / 29 | **6 / 6** | 0 / 0 |

- **コーディング**　生成したPythonをアサーションで実行しました。3ティアとも10課題中9課題、30件中29件を通過し、同じ `flatten` 課題が失敗しました。
- **Agent**　JSON形式のツール呼び出しを評価しました。`q4km` は日本語の「ツール不要」課題で誤ってツールを呼び、compact系は6問すべてに正しく回答しました。
- **日本語**　かな比率、中国語簡体字専用文字、外国語文字の混入を8問で計測しました。どのティアにも簡体字の混入はありませんでした。
- **作文**　`max_tokens=2048`、貪欲デコードで各ティア1サンプルを生成し、外部LLM評価者が5項目を各10点で採点しました。`q4km` は8.0、`q4_compact` は**8.2**、`q4_compact_h4` は6.0でした。h4は語形崩れ（例「コラベーション」）が減点されました。各1サンプルのため平均値ではなく参考値です。
- 文脈内の個数を数える課題は、実行ごとにティア間で0〜1点揺れました。単発の差はノイズとして扱います。生データとスクリプトは `bench/jetson_sweep/` にあります。

### 設計判断と測定結果

16K窓のデコードでは、専門家キャッシュから外れた重みをNVMeから読む時間と、dense重みをメモリから読む時間が支配的でした。投機的prefetch、別のキャッシュ挿入方式、退避対象のaging、ページキャッシュ読み込みは実機で比較し、速度が下がった案を戻しました。prefillではMoE gate/up重みをshared memoryにまとめて読み込む変更により、中央値が45.9から47.7 tok/s（+3.9%）になりました。行単位の演算と順序は維持し、PPL 7.239を参照帯7.231〜7.232と照合しています。`score-reference` は公式GGUFと同じトークンIDを両エンジンに与えるため、トークナイザー差を混ぜずに精度を比較できます。[最適化記録](bench/jetson_sweep/OPT-NOTES.md)・[採点器](bench/score_reference.cu)・[prefillの比較記録](https://github.com/SORALNV/Qwen4-for-JetsonOrinNano/commit/755e7c3)

**速度・品質の梯子**（生CLIベンチ、12,288トークン窓・より小さいリザーブ —
窓を縮めると生成速度は上がる）:

| ティア | 生成 | PPL（CLI `--ppl`プロトコル、4,096トークン） | 基準比 |
|---|---:|---:|---:|
| `q4km` | 11.2 tok/s | 5.127 | — |
| `q4_compact` | 16.0 tok/s | 5.207 | +1.5% |
| `expQ3` | 19.6 tok/s | 5.472 | +6.7% |
| `expQ2` | 26.5 tok/s | 6.043 | +17.9% |

**ヘッド再量子化ティア（`q4_compact_h4`）** — `q4_compact` と同じ重みで、出力ヘッドの
417MB Q6_KだけをQ4_K（286MB、生成ステップごとに全量読む）へ再量子化したもの。
専門家パックは共有したまま、既存ファイルからその場で生成します:

```bash
make orin-rehead
./orin-rehead ~/models/qwen4-orin/q4_compact.orin_dense ~/models/qwen4-orin/q4_compact_h4
ln -s q4_compact.orin_exp ~/models/qwen4-orin/q4_compact_h4.orin_exp
```

16,384トークン窓での実測: ヘッドargmaxカーネルが 6.58 -> 4.00 ms/step、貪欲デコードの
交互比較中央値は約13.0 -> 約13.9 tok/s（h4が6ラウンド全勝）。スコア基準PPLは
`q4_compact` の7.227に対し7.280（+0.7%）、llama.cppとの貪欲一致 1759/1765、
top-1一致 1173/1176、15k多針検索は14,813トークンのプロンプトで5/5正解。
再量子化はggmlの `quantize_row_q4_K_ref` の完全な移植で、検証512ブロック中512ブロックが
バイト一致しています（`test_q4k.cpp`）。

## なぜ速いか

- **NVMe専門家ストリーミング + GPU常駐LRU専門家キャッシュ。** 10,240個のMoE専門家テンソルは
  8GBに載らないため、NVMe上でmmapし、ホットな専門家だけを空きメモリに応じたサイズの
  GPUキャッシュへ昇格させる
- **CUDAグラフ**による1トークン生成ステップの高速化（グラフキャプチャ安全なバッチ処理）
- **融合/自作カーネル**: compact量子フォーマット・RMSNorm/SiLU/gated演算・ヘッドargmax・
  サンプリング。decodeはcuBLASに依存せず、融合バッチprefillパスが16Kプロンプトで
  約43 tok/sを維持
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
