#!/usr/bin/env python3
# fix_tests.py — 実測ptokから線形モデルをフィットし、未実行テストの段落数を再調整する。
#   ptok = a*文数 + b*段落数 + c(kind)
# フィットデータ: multi_4096 シードの n=50/70/80 プローブ実測 (2596/3466/3938)
# 検証: multi_8192 (n=172) 実測 8838
import json
import random
import sys

sys.path.insert(0, "/Users/sora/LocalModel/orin-qwen4/bench/niah")
import gen_tests as G

TESTS_IN = "/tmp/tests.jsonl"
TESTS_OUT = "/tmp/tests_fixed.jsonl"

# 実測値 (jetson run_orin.log / gen_tests.py 較正プローブ)
FIT = [(50, 2596), (70, 3466), (80, 3938)]
VALID = {"multi_8192": (172, 8838)}

# 目標プロンプトトークン (12k は orin ctx 12288 対し安全マージン)
TARGET = {
    "count_8192": 7900, "single50_8192": 7900,
    "single90_12288": 11700, "multi_12288": 11700,
    "count_12288": 11700, "single50_12288": 11700,
    "multi_15360": 14900,
}
# 済みテスト (プロンプト不変)
DONE = {"essay", "multi_4096", "count_4096", "multi_8192"}

CHARS_PER_TOK = 1.59  # multi_4096: 6270 chars / 3938 tok

MULTI_ITEMS = G.MULTI_ITEMS
NEEDLE_MULTI = "【重要な記録】%sに保管されている%sには、合言葉「%s」が記されている。"
NEEDLE_SINGLE = ("【重要な記録】図書館のロッカー%d番の中に%sのカードがあり、"
                 "合言葉「%s」が記されている。")
QUERY_MULTI = ("本文中に記された5つの合言葉をすべて列挙してください。"
               "鍵・封筒・手帳・定規・コインのそれぞれについて「鍵: XXXX」の形式で一行ずつ答え、"
               "それ以外は書かないでください。")
QUERY_SINGLE = "図書館のロッカーの中にある%sのカードに記された合言葉をそのまま答えてください。英数字を正確に、他には何も書かないでください。"
QUERY_COUNT = "本文の中で「りんご」という単語は何回出現しますか？数字のみを答えてください。"


def sents_for(seed, n):
    """build_paras と同一の RNG 呼び出し列を複製して総文数を数える"""
    rng = random.Random(seed)
    total = 0
    for i in range(n):
        k = rng.randint(2, 3)
        rng.sample(G.SENT_TEMPLATES, k)
        for _ in range(k):
            rng.randint(3, 96)
        total += k
    return total


def overhead_chars(kind):
    if kind == "multi":
        n = sum(len(NEEDLE_MULTI % (p, it, "0000")) for it, p in MULTI_ITEMS)
        return n + len(QUERY_MULTI) + 2
    if kind in ("single50", "single90"):
        n = len(NEEDLE_SINGLE % (123, "赤", "0000"))
        q = len(QUERY_SINGLE % "赤")
        return n + q + 2
    if kind == "count":
        return 9 * len(G.APPLE_SENT) + len(QUERY_COUNT) + 2
    return 0  # essay: haystack なし


def solve():
    s1 = json.loads(open(TESTS_IN).read().splitlines()[1])  # multi_4096 の seed
    seed1 = s1["seed"]
    A = []
    for n, ptok in FIT:
        A.append((sents_for(seed1, n), n, ptok))
    (s0, n0, t0), (s1_, n1, t1), (s2, n2, t2) = A
    # 連立: a*s + b*n + c = t
    d1 = (t1 - t0, s1_ - s0, n1 - n0)
    d2 = (t2 - t0, s2 - s0, n2 - n0)
    det = d1[1] * d2[2] - d1[2] * d2[1]
    a = (d1[0] * d2[2] - d1[2] * d2[0]) / det
    b = (d1[1] * d2[0] - d1[0] * d2[1]) / det
    c = t0 - a * s0 - b * n0
    return a, b, c


def main():
    a, b, c = solve()
    ov_multi = overhead_chars("multi") / CHARS_PER_TOK
    print("[fit] a=%.3f b=%.3f c=%.1f (multi overhead chars→tok: %.0f)"
          % (a, b, c, ov_multi))

    # 検証
    tests = [json.loads(l) for l in open(TESTS_IN)]
    by_id = {t["id"]: t for t in tests}
    for tid, (n, ptok_actual) in VALID.items():
        seed = by_id[tid]["seed"]
        pred = a * sents_for(seed, n) + b * n + c
        print("[valid] %s n=%d actual=%d pred=%.0f (%.1f%%)"
              % (tid, n, ptok_actual, pred, 100 * (pred - ptok_actual) / ptok_actual))

    out = []
    for t in tests:
        if t["id"] in DONE or t["kind"] == "essay":
            out.append(t)
            continue
        kind, seed = t["kind"], t["seed"]
        target = TARGET[t["id"]]
        ov = c + (overhead_chars(kind) - overhead_chars("multi")) / CHARS_PER_TOK
        best = None
        for n in range(20, 600):
            pred = a * sents_for(seed, n) + b * n + ov
            d = abs(pred - target)
            if best is None or d < best[0]:
                best = (d, n, pred)
        _, n_new, pred = best
        t2 = G.build_test(kind, target, n_new, seed)
        t2["id"], t2["engine"] = t["id"], t["engine"]
        t2["max_tokens"] = t["max_tokens"]
        print("[fix] %-16s n_paras %d→%d pred=%.0f target=%d"
              % (t["id"], t["n_paras"], n_new, pred, target))
        out.append(t2)

    with open(TESTS_OUT, "w") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print("[fix] wrote %s" % TESTS_OUT)


if __name__ == "__main__":
    main()
