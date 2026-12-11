#!/usr/bin/env python3
# report.py — results_orin.jsonl と results_llama.jsonl を前後比較表に集計する。
import json
import sys

KIND_LABEL = {
    "essay": "長文生成 (640 tok)",
    "multi_4096": "複数針検索 5本 (4k)",
    "count_4096": "出現回数カウント (4k)",
    "multi_8192": "複数針検索 5本 (8k)",
    "count_8192": "出現回数カウント (8k)",
    "single50_8192": "単針検索 50%深度 (8k)",
    "single90_12288": "単針検索 90%深度 (12k)",
    "multi_12288": "複数針検索 5本 (12k)",
    "count_12288": "出現回数カウント (12k)",
    "single50_12288": "単針検索 50%深度 (12k)",
    "multi_15360": "複数針検索 5本 (15k, ctx16kのみ)",
}


def load(path):
    try:
        return {json.loads(l)["id"]: json.loads(l) for l in open(path)}
    except FileNotFoundError:
        return {}


def main():
    orin = load(sys.argv[1] if len(sys.argv) > 1 else "results_orin.jsonl")
    llama = load(sys.argv[2] if len(sys.argv) > 2 else "results_llama.jsonl")

    print("%-34s | %-22s | %-22s" % ("テスト", "llama.cpp q4km (改造前)", "orin-qwen4 q4_compact"))
    print("%-34s-+-%-22s-+-%-22s" % ("-" * 34, "-" * 22, "-" * 22))
    for tid, label in KIND_LABEL.items():
        o, l = orin.get(tid), llama.get(tid)
        def fmt(r):
            if r is None:
                return "(未実施)"
            if "error" in r:
                return "ERROR: " + r["error"][:30]
            s = "score=%s" % r.get("score")
            pt = r.get("prompt_tokens")
            w = r.get("wall_s")
            tps = r.get("gen_tps")
            pp = r.get("prefill_tps")
            parts = [s]
            if pt:
                parts.append("ptok=%d" % pt)
            if pp:
                parts.append("pp=%.1f t/s" % pp)
            if tps:
                parts.append("gen=%.1f t/s" % tps)
            if w:
                parts.append("%.0fs" % w)
            return " ".join(parts)
        print("%-34s | %-22s | %-22s" % (label, fmt(l), fmt(o)))

    # エッセイの文字数・繰り返し率
    for name, d in (("llama", llama), ("orin", orin)):
        e = d.get("essay")
        if e and e.get("text"):
            txt = e["text"]
            print("\n[%s essay] chars=%d 末尾200字: %s" % (name, len(txt), txt[-200:]))

    print()
    for name, d in (("llama", llama), ("orin", orin)):
        for tid, r in d.items():
            if r.get("score") is not None and r["score"] < 1.0:
                print("[miss] %-6s %-16s score=%s answer=%s"
                      % (name, tid, r["score"], (r.get("answer") or "")[:120].replace("\n", " / ")))


if __name__ == "__main__":
    main()
