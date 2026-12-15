# Jetson Qwen4: llama.cpp から orin-qwen4 まで

2026年12月15日時点の開発経緯、設計理由、実機測定、ベンチマークの選定理由をまとめる。ここでいう出発点は、Jetson Orin Nano Super 上の公式 llama.cpp で Qwen4-35B-A3B を動かした状態。別マシン・別モデルの M1 Max / Qwen3.8 向け Metal 改造は対象外。

関連資料: [README](../README.ja.md) · [比較手順](../bench/README.md) · [長文評価](../bench/niah/RESULTS.md) · [decode最適化記録](../bench/jetson_sweep/OPT-NOTES.md) · [2026-12-12 sweep集計](../bench/jetson_sweep/RESULTS-20261212.md)

## まず結論

Qwen4-35B-A3B は総重みを 8 GB のメモリに置けない。公式 llama.cpp の実測構成では MoE expert を CPU 側から mmap / NVMe 経由で読み、16K 文脈で約 **1.20〜1.42 tok/s** の decode だった。そこで、モデル形式の読み込みから CUDA 演算、expert I/O、キャッシュ、HTTP サーバーまでを Orin Nano 向けに作り直した。

同一 Jetson、16,384-token 窓での現在の比較は次のとおり。

| 構成 | Prefill | Decode | 6,000字要約3件の合計時間 |
|---|---:|---:|---:|
| 公式 llama.cpp 1.1.1 CUDA、CPU MoE、KV q8_0 | 12.1〜17.7 tok/s | 1.20〜1.42 tok/s | 191.0秒 |
| orin-qwen4 `q4km` | 36.1〜38.6 tok/s | 5.96〜8.03 tok/s | 57.1秒 |
| orin-qwen4 `q4_compact` | 40.8〜43.1 tok/s | 4.5〜10.5 tok/s（固定トークン計測 8.78） | 56.5秒 |

表は [READMEの実測条件](../bench/README.md) にある16Kサーバー比較。Prefillは約2.4倍、decodeは概ね5〜7倍、3件の要約は約3.4倍短縮した。decode は expert cache のヒット率と NVMe の完了順に左右されるため、可変長チャットの値だけでエンジンの差を断定しない。固定トークン列を使う測定では、同じ1,024入力トークンと512 decode stepを処理させ、現行 `q4_compact` が8.78 tok/s、ひとつ前のビルドが8.15 tok/sだった。

## 出発点と制約

- **モデル**: Qwen4-35B-A3B。MoE の expert 群だけで10,240個あり、全重みを Jetson の8 GBに常駐できない。1 token あたりの演算が一部 expert に限られる特性を使い、必要な expert を読み込む方式が候補になる。
- **基準実装**: upstream llama.cpp の CUDA Release 1.1.1。より古い `b9752` は `qwen4exp` を認識せず起動できなかったため、動作する公式版を比較対象にした。dense層はGPU、MoE expertはCPU/mmap、KV cacheはq8_0、Flash Attention有効、context 16,384、slot 1。
- **実機条件**: Jetson Orin Nano Super 8 GB、NVMe、MAXN_SUPER、クロック固定。性能は同一端末を他の推論に使わずに測った。全結果がこの1台に依存する。
- **外せない要件**: 16K文脈を保つ。短い窓に落として速度を稼ぐのではなく、品質を確認しながら同じ窓で比較する。

初期公開版には12,288-token設定の測定もあった。ユーザー要件に合わせて16,384へ戻し、ベンチも16Kを基準に再実行した。初期の12K表や、負荷条件の異なる raw CLI 数値と、後の16Kサーバー表は直接比較しない。

## エンジンの構成と採用理由

1. **GGUFを実行用形式にパック**: `orin-pack` がモデルを `.orin_dense` と `.orin_exp` に分ける。dense重み、expert、埋め込み等を独自CUDAカーネルが扱う形式にする。
2. **expertはNVMeから必要時に読む**: 全expertをRAMに置けないため、expertファイルをNVMeに置き、Linux `io_uring` の `O_DIRECT` 読み込みで必要な重みを取得する。
3. **GPUから直接参照できるLRU expert cache**: 使用頻度の高いexpertを、他のモデル領域を除いた残メモリに収まる数だけ保持する。cache missは退避slotへの直接読み込みを行い、CPUコピーを避ける。16K比較ではモデル tier に合わせて `q4km` は1,400 slots、compact系は1,800 slotsを設定した。
4. **decode向けCUDA処理**: persistent matvec grid、量子化形式別の逆量子化・行列ベクトル、RMSNorm/SiLU/gated演算、出力head argmax等の融合カーネルとCUDA Graphを使う。一般GPU向けの汎用性より sm_87 / 8 SM / 8 GBでの動作を優先した。
5. **prefillと会話用サーバー**: batch prefill、繰り返しpromptのprefix cache、OpenAI互換HTTP API、TTFT・prefill/decode速度・cache hitなどの `/metrics` を実装した。Piからcoding agentとして使えるよう、状態表示と16Kモデル設定も合わせた。

これを作った理由は、llama.cppの実装が悪いからではなく、8 GBで全expertを扱う際のデータ移動と汎用性のコストが大きかったため。特定端末のメモリ配置と演算形に合わせ、毎token必要な処理を減らしてNVMe読み込みを重ねる設計にした。

## 主な変更の時系列

| 時期・commit | 変更 | ねらい・確認結果 |
|---|---|---|
| 12/11 `84cec64` | 独自CUDA engineを公開。packer、CLI、OpenAI互換server、expert cache、量子化kernel、NIAH基盤を追加 | 8 GBでQwen4を動かすための全体構成を成立させた。初期READMEの速度目安はllama.cpp約1.5 tok/s、`q4km` 11.2、`q4_compact` 16.0 tok/s（12K raw CLI条件）。 |
| 12/11 `107a766`, `3ca8fc6`, `c122a8f` | 長文fixtureのtoken数校正、llama.cpp起動・計測、集計レポートを追加 | プロンプト文字数ではなく、サーバーが数えたtoken数で4K/8K/12K/15Kを合わせる。両エンジンに同じseed・質問を与える。 |
| 12/11 `7a4cebd` | repository名を変更し、contextを16Kへ復帰 | 以前の12K設定が要件に届かなかったため修正。Pi/server設定も16,384に合わせた。 |
| 12/12 `79c4b6f` | batch prefill・prompt retry処理を改善し、Qwen4 tokenizerをupstreamに一致させ、`check-tokenizer` と `score-reference` を追加 | tokenizer差で異なるID列を比較する誤りを防ぐ。同じtoken ID列を両engineに評価させる採点基盤を作り、キャッシュ済みturnを再試行する際の再計算も減らした。626,296 IDs / 24 streamでparityを確認。 |
| 12/12 `db459dd` | llama.cppとの16K速度・精度比較を日英READMEへ整理 | 12K/16Kや違う採点protocolを混ぜず、同一条件の表を公開。 |
| 12/12 `e96880b` | persistent matvecのgrid上限を実際のGPU occupancyに合わせる | 固定128/256 blockが8 SMのOrinで過剰だったためoccupancyを照会。GPU step 40.61→40.24 ms、個別kernelは改善したが壁時計差はノイズ範囲。数値演算は不変。 |
| 12/12 `5000ee7`, `a117809` | `orin-rehead` と `q4_compact_h4` を追加 | 毎decode step読む417 MBのQ6_K出力headをQ4_K 286 MBにしてhead kernelを6.58→4.00 ms/stepに短縮。decode中央値は約13.0→13.9 tok/s。512ブロックでggml参照出力とbyte一致。PPLは単回で7.227→7.280（約+0.7%）のため、速度向上と品質コストを併記。 |
| 12/13 `5e9f4f8`, `a415f72`, `0d3d46b` | 固定条件のtier評価、coding/agent/Japanese評価、16K essay生出力、README比較を公開 | 速度だけでなく、コード実行・JSON tool call・日本語混入・作文も測り、各tierの向き不向きを分けた。 |
| 12/13 `29e49cb`, `03e0e41` | 16K decodeのprofileとA/B最適化を記録 | NVMe、dense読み込み、headの内訳から律速を確認。prefetchやcache方針変更で逆効果になった案を戻した。 |
| 12/15 `14a03b1` | occupancy cacheのkeyにdynamic shared memory量も含める | dynamic SMEMを使うkernelが実際より少ないSMEM量でoccupancyを計算していたため修正。15,980-token prefillは37.87→37.56 tok/sで測定ノイズ内。次のSMEM kernel用の正しさ修正。 |
| 12/15 `755e7c3` | prefill MoE p1でgate/up重みをshared memoryへ一括stage | 約74 KBを多数の依存mapped loadで読む遅延を、並列bulk load後のSMEM計算へ変更。prefill中央値45.9→47.7 tok/s（約+3.9%、2回ずつの比較で+4〜6%）。PPL 7.239は基準帯7.231〜7.232内。SMEMを確保できない場合はglobal-readへfallback。 |

### model tierの意味

- **`q4km`**: 元のQ4_K_Mを追加量子化せず、独自runtime形式へlossless repackした品質基準。
- **`q4_compact`**: 独自のcompact重み表現を使う実用tier。変換スクリプトの一部は開発時のone-offで、公開repoに完全な再生成手順がないため、配布時はdenseファイルを含めている。`q4km`と比べPPLが数%上がる一方、dense領域が小さく、同じ8 GBでexpert cacheを増やせる。
- **`q4_compact_h4`**: `q4_compact`と同じ構成で、出力headだけQ6_KからQ4_Kへ再量子化した派生tier。別engineではなく、同じengineがtensor headerのquant typeを見て処理する。
- **`expQ3` / `expQ2`**: 初期の速度探索用にexpertをさらに3-bit/2-bitへしたtier。参考の12K raw CLI速度は19.6 / 26.5 tok/sだったが、これは16Kの主比較とは別条件。ユーザー要望に沿い、Q4〜Q2単体の精度比較を本レポートの結論には使わない。

## 比較ベンチマークの設計

### 何を優先して選んだか

大規模な汎用ベンチマークを一つ走らせるのではなく、実際の用途（Pi coding agent、16Kの日本語文脈、8 GBでのNVMe offload）と故障モードに対応する小さく再現可能な測定を組み合わせた。固定した公開コーパスでtoken-levelの差を測り、実際の長文検索・コード実行・tool-call・日本語文章で使い勝手を確認する構成。速度は壁時計と同一token列の両方で測り、可変出力長やtokenizer差を性能差に混ぜないようにした。

WikiText-2 testは公開元commitとファイルhashを固定し、1,256,449 bytesの同一テキストを使う。長文fixtureもseed・paragraph数・hashを固定し、serverのtokenizerで目標長を校正する。これにより、別の日に再実行しても入力の中身やtoken数が変わらない。

### 共通の実行条件

| 項目 | 条件 |
|---|---|
| device | Jetson Orin Nano Super 8 GB、MAXN_SUPER、クロック固定、NVMe |
| upstream | llama.cpp公式1.1.1 CUDA Release、GPU dense + CPU MoE、mmap、KV q8_0、Flash Attention、16,384 context、1 slot |
| orin | 同じQwen4 Q4_K_M由来の重み、16,384 context、server 1 slot、thinking off、temperature 0。固定プロファイル比較ではreserve 850 MiB。 |
| reference | 公開upstream llama.cpp libraryでGGUFのtoken IDとlogit referenceを生成。両engineに同じtoken IDを渡す。 |

### 選定した評価と結果

| 評価 | 内容・選定理由 | 主な結果 | 読み方の注意 |
|---|---|---|---|
| **実機速度** | 6,000字の英語passageを3件要約。実利用に近いprefill+生成+HTTP応答の時間を測る。別に同じWikiText token ID列を強制入力する固定token計測を用意し、可変出力を排除する。 | 16K比較でllama.cpp 191.0秒、q4km 57.1秒、compact 56.5秒（要約3件）。固定token列のcompact decode 8.78 tok/s。 | 要約は生成長が一定ではないため、GPU kernel単体速度とは別指標。decode範囲はcache missにより広い。 |
| **PPL / next-token** | 標準的な公開文章で、語彙確率が元モデルにどれだけ近いかを数値化する。`llama-reference`がupstreamのlogitをpacked保存し、両engineを同じtoken列で採点。 | 8つの512-token excerptの各後半255箇所、計2,040 targetを評価。最新tier値: q4km 7.067、compact 7.232、h4 7.292。greedy agreementは94.1%、87.0%、85.2%。 | PPLは実測間で約±0.03〜0.08揺れる。数値の小差を断定的な品質差としない。8 excerptごとにstateをresetするので「16K長の情報検索」自体は測っていない。 |
| **長文検索 (NIAH)** | 304段落の日本語文書の異なる深さに、5つの物品とcodeを埋める。単一needleを50%/90%へ置くケースも作る。16K対応の本質である位置依存のretrievalを見る。 | llama.cppとorinは各テスト長・深さで概ね満点。16K follow-upでcompactは15,201-token promptから5/5、q4kmは14,813-token promptから5/5。 | 一回ずつのgreedy結果。retrievalは通っても数え上げや推論全般が保証されるわけではない。 |
| **数え上げ** | 日本語haystack中に「りんご」を9回置き、4K/8K/12K等で数える。長文で位置をまたぐ集計を試す。 | 結果が実行間で0〜1点揺れた。llama.cppもorinも一部長さで外した。 | 少数の一発課題なのでtierの優劣を主張しない。 |
| **短答12問** | 算数、Pythonの出力、日本語順序・抽出、簡単な記録推論。完全一致で簡潔な指示追従を見る。 | llama.cpp 4/12、q4km 5/12、compact 6/12。 | Markdownや説明を添えると答え自体が正しくても失点。実行間ノイズ範囲で、主要な品質結論にしない。 |
| **coding 10課題** | two-sum、FizzBuzz、回文、文字列処理、flatten、Roman numeral、binary search、dedupe、編集距離、頻度上位語。生成Pythonを実行し、3 asserts/課題で採点。実コードの動作を文章judgeより直接確認できる。 | 3 tierすべて9/10課題、29/30 asserts。同じflatten課題が失敗。 | 課題数は小さく、SWE-bench等の標準的な実repo修正ベンチではない。 |
| **Agent JSON 6課題** | 天気・計算・英日no-tool・メール・便選択で、tool選択、引数、JSONだけの出力を採点する。Pi tool-useの基本故障を小さく再現する。 | q4km 5/6、compactとh4は6/6。q4kmは日本語no-toolで誤ってtoolを呼んだ。 | 合成tool schemaを使うformat testであり、実サービス連携の総合agent benchmarkではない。 |
| **日本語8 prompt** | 説明文、日記、ビジネスメール、要約、レシピ、敬語、俳句、用語説明。かな比率、中国語簡体字専用文字、キリル/ギリシャ/ハングル、空出力を調べる。 | 全tierで中国語専用字の混入0、空出力0。 | 文字種の自動検査で意味・文法・文章の良さを直接採点していない。 |
| **Essay 16K** | 正解が一つでない「日本の地方都市の未来」批評文。生成上限2,048、temperature 0、thinking offでllama.cppと3 tierを再生成し、全て`stop`完走した同条件サンプルをGemini 4 Hydrogenが5観点（指示追従・論理・具体性・自然さ・批評性）各10点で評価。open-ended qualityを見るために選んだ。 | llama.cpp 7.4、q4km 8.0、compact 8.2、h4 6.0（5観点の平均）。 | 1サンプル/tier・1 judgeの主観評価。統計的な平均や一般的な文章能力の順位ではない。初回の上限不揃い/途中打ち切り採点は無効とし、この条件を揃えた再評価に置き換えた。 |
| **tokenizer parity** | corpus、日本語、結合文字、emoji、code、空白、長い文字列、chat markerの24 streamをupstream tokenizerと比較。 | 626,296 token IDsが一致。 | これは品質ベンチではなく、比較入力のtokenizer差を取り除く前提テスト。 |

### 最新3 tierの組み合わせ評価

同一engine binary、16K context、EFFORT off、greedy、thinking offで実行した結果。数値は[日本語READMEのワークロード別比較](../README.ja.md)に対応する。

| Tier | PPL | llama.cppとのgreedy agreement | Coding | Agent JSON | 日本語: 簡体字混入 / 空出力 | Gemini essay |
|---|---:|---:|---:|---:|---:|---:|
| `q4km` | **7.067** | **94.1%** | 9/10・29/30 | 5/6 | 0/0 | 8.0 |
| `q4_compact` | 7.232 | 87.0% | 9/10・29/30 | **6/6** | 0/0 | **8.2** |
| `q4_compact_h4` | 7.292 | 85.2% | 9/10・29/30 | **6/6** | 0/0 | 6.0 |

この結果から「全用途で常に一番のtier」は決まらない。PPLとnext-token一致を重視するならq4km、速度・メモリと品質の釣り合いならq4_compactが候補。h4はhead読み込みを減らす速度オプションだが、PPL・agree・単発作文の全てでcompactより良かったとは言えない。ユーザーは品質を保ちながら速くする方針としてq4_compact系を選んだ。

## 16K decodeで何が律速し、何を採用しなかったか

`q4_compact`、16-token prompt、192-token greedy decode、ctx 16,384の同一CLI workloadを3回profileした。初期値は約13.0〜15.1 tok/s（66.4〜76.9 ms/token）。内訳から次を確認した。

- expert cache hit率は約89〜92%。missするたびにexpert重みをNVMeから読む時間が支配的で、約32 miss × 2.9 MB ÷ 約2.4 GB/sが約38 ms/tokenのI/O待ちと整合した。
- dense側は毎step約1.4 GBを読み、実測約93.4 GB/s。LPDDR5の理論帯域102 GB/sの約92%に達していた。
- headのQ6_Kは417 MBを毎decode step読むため、head argmax kernelも約6.6 ms/stepを占めていた。

このprofileで律速が分かったため、一般的な「prefetchを足す」「cacheを賢くする」を無条件に採用せず、同じprompt/生成長でA/B測定した。

| 変更候補 | 実測 | 判断 |
|---|---:|---|
| 既定LRU・prefetchなし | 66.4 / 73.0 / 76.9 ms/token | 基準として維持 |
| middle-insert / LIP | 77〜103 ms/token | cache missを改善せず、悪化 |
| speculative prefetch k=1/2 | 96〜141 ms/token | NVMeの競合・誤予測読み込みが増え、悪化 |
| eviction aging | 77〜91 ms/token | 主因はcapacity missなので改善なし |
| buffered/page-cache read | 123〜129 ms/token | pinned cacheで空きDRAMが乏しく、copy/reclaim負荷で悪化 |

結論は「decodeはsoftwareでどこまでも速くできる」ではなく、16KではNVMe miss配送とLPDDR bandwidthがほぼ上限。測って劣化した案は戻した。大きなdecode向上にはRAM/NVMe等ハードウェアの余裕が必要という評価になった。

一方、prefillのnsys/ncu profileではp1のmapped weight loadが依存ロード中心で、SM issue約26.5%、warps in flight約31%、重みread約9〜11 GB/sだった。compute peakや全体帯域を使い切っていないmemory-latency bottleneckと判断。単純にblockを分割すると、q8中間値の32-lane単位の量子化・scale計算と出力配置を壊すことが分かり、その試行はリバートした。代わりに64 gate/up row（blockあたり約74 KB）をdynamic shared memoryへ先に並列stageし、同じ行の演算順で計算する方法を採用した。2回ずつの比較でprefill medianは45.9→47.7 tok/s。PPLは7.239で基準帯7.231〜7.232内だった。

## 限界と、結果の使い方

- すべてOrin Nano Super 8 GBの一台での値で、別Jetsonやdesktop GPUへ外挿できない。
- PPLは8個の短いexcerptで2,040位置を採点する。16K contextを確保した設定でのlogit比較だが、個々のnext-token予測で最大511 tokenの履歴を使うため、15K検索の代わりではない。
- NIAHは長文の正確なretrieval、codingは小さなPython assert、Agentは6つのJSON tool schema、日本語は文字種チェックである。それぞれの得意領域だけを測る。
- Essayは生成条件を揃えたが1サンプル/tier。Geminiの採点は参考値であり、h4の一文の誤りだけで一般的な文章能力の結論は出せない。
- short-answerとcountは少数例でばらつきがあり、READMEでも傾向と断定していない。
- ここにあるのは用途に絞った再現可能な実機ベンチで、MMLU、SWE-bench、LongBench等の包括的な標準suiteを実行したという主張ではない。

したがって公表時は、**16Kの同一実機速度**、**token-level PPL/agreement**、**15K retrieval**、**小規模coding/agent/Japanese評価**を別々に示す。単一の「性能スコア」にまとめず、品質と速度のトレードオフ、サンプル数と条件を一緒に記す。
