#!/usr/bin/env python3
# probe_fix.py — 未実行テストを orin-server に実プローブ (max_tokens=1) し、
# 目標プロンプントークン数になるよう段落数を再調整して tests.jsonl を書き換える。
# 12k 目標は 11700 (ctx 12288 の安全マージン)。15360 は orin ctx を超えるため
# multi_12288 の実測 tok/para から外挿する (llama ctx 16384 には十分余裕)。
import json
import sys
import urllib.request

sys.path.insert(0, ".")
import gen_tests as G

URL = "http://127.0.0.1:8082"
TARGET = {
    "count_8192": 7900, "single50_8192": 7900,
    "single90_12288": 11700, "multi_12288": 11700,
    "count_12288": 11700, "single50_12288": 11700,
    "multi_15360": 14900,
}
DONE = {"essay", "multi_4096", "count_4096", "multi_8192"}
OV = 400  # 針・質問・テンプレートの固定オーバーヘッド概算 (トークン)


def probe(t):
    body = {"messages": t["messages"], "max_tokens": 1, "temperature": 0}
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=2400) as r:
        return json.loads(r.read())["usage"]["prompt_tokens"]


def main():
    tests = [json.loads(l) for l in open("tests.jsonl")]
    out = []
    tpp_12288 = None
    for t in tests:
        if t["id"] in DONE or t["kind"] == "essay":
            out.append(t)
            continue
        kind, seed, n_cur = t["kind"], t["seed"], t["n_paras"]
        target = TARGET[t["id"]]
        if t["id"] == "multi_15360":
            if tpp_12288 is None:
                print("[probe] ERROR: multi_12288 result missing for extrapolation")
                sys.exit(1)
            n_new = max(1, round((target - OV) / tpp_12288))
            print("[probe] %s extrapolate n=%d (tpp=%.2f)" % (t["id"], n_new, tpp_12288))
        else:
            ptok = probe(t)
            n_new = max(1, round(n_cur * target / ptok))
            print("[probe] %-16s n=%d ptok=%d → n=%d" % (t["id"], n_cur, ptok, n_new))
            if t["id"] == "multi_12288":
                tpp_12288 = (ptok - OV) / float(n_cur)
        t2 = G.build_test(kind, target, n_new, seed)
        t2["id"], t2["engine"] = t["id"], t["engine"]
        t2["max_tokens"] = t["max_tokens"]
        out.append(t2)

    with open("tests.jsonl", "w") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print("[probe] tests.jsonl updated (%d tests)" % len(out))


if __name__ == "__main__":
    main()
