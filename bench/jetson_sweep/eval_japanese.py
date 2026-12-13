#!/usr/bin/env python3
# eval_japanese.py — 日本語出力の品質指標を測る 8 プロンプト。
# 指標: 文字数, かな比率, 簡体字(中国語専用字)の混入, キリル/ギリシャ/ハングル文字の混入。
# 使い方: python3 eval_japanese.py --url http://127.0.0.1:8082 --tier q4km --out out.jsonl
import argparse, json, re, urllib.request

# 中国語簡体字専用で日本語には通常現れない文字（繁体字・日本の新字体とは形が違うもの）
CN_ONLY = "这时说请谢门电车东贝长书头专见觉语读让记论设许词译问间阳开热轻马鱼风飞龙广观关买线划层层"
CN_ONLY = "".join(sorted(set(CN_ONLY)))
HIRA = re.compile(r"[ぁ-ゖー]")
KATA = re.compile(r"[ァ-ヺー]")

TASKS = [
    {"id": "essay_edgai", "prompt": "エッジAIの利点と課題について、400字程度で説明的な文章を書いてください。"},
    {"id": "diary_style", "prompt": "「秋の夜長に読書をした」ことをテーマに、日記風の文章を300字程度で書いてください。"},
    {"id": "biz_mail", "prompt": "納品の遅れについて取引先に謝罪するビジネスメールを、件名付きで書いてください。"},
    {"id": "summary", "prompt": "「リモートワークは通勤時間の削減になる一方、チームの連携が難しくなる」という意見について、賛否両論を200字程度でまとめてください。"},
    {"id": "recipe", "prompt": "カレーライスの作り方を手順書の形式で書いてください。"},
    {"id": "keigo", "prompt": "来店客に店舗の閉店時刻を丁寧に案内する文章を、敬語を使って書いてください。"},
    {"id": "haiku", "prompt": "「冬の朝」を題材に、五七五の俳句を3句作り、それぞれに一言説明を添えてください。"},
    {"id": "explain_term", "prompt": "「量子化」という技術用語を、中学生にもわかるようにやさしく説明してください。"},
]


def analyze(text):
    n = len(text)
    kana = len(HIRA.findall(text)) + len(KATA.findall(text))
    cn = sorted({c for c in text if c in CN_ONLY})
    return {"chars": n,
            "kana_ratio": round(kana / n, 3) if n else 0.0,
            "cn_simplified_hits": {c: text.count(c) for c in cn},
            "cyrillic": len(re.findall(r"[\u0400-\u04FF]", text)),
            "greek": len(re.findall(r"[\u0370-\u03FF]", text)),
            "hangul": len(re.findall(r"[\uAC00-\uD7AF]", text))}


def post_chat(url, prompt, max_tokens=800, timeout=600):
    body = {"messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0,
            "enable_thinking": False, "stream": False}
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = []
    agg = {"kana": [], "cn_hits": 0, "scripts": 0, "empty": 0}
    for task in TASKS:
        try:
            resp = post_chat(args.url, task["prompt"])
            text = resp["choices"][0]["message"]["content"] or ""
        except Exception as e:
            results.append({"tier": args.tier, "id": task["id"],
                            "error": f"request: {e}"})
            continue
        m = analyze(text)
        agg["kana"].append(m["kana_ratio"])
        agg["cn_hits"] += sum(m["cn_simplified_hits"].values())
        agg["scripts"] += m["cyrillic"] + m["greek"] + m["hangul"]
        if not text.strip():
            agg["empty"] += 1
        results.append({"tier": args.tier, "id": task["id"], "metrics": m,
                        "response": text})
        print(f"{task['id']}: chars={m['chars']} kana={m['kana_ratio']} "
              f"cn={sum(m['cn_simplified_hits'].values())}", flush=True)

    summary = {"tier": args.tier,
               "mean_kana_ratio": round(sum(agg["kana"]) / len(agg["kana"]), 3) if agg["kana"] else 0,
               "cn_simplified_total": agg["cn_hits"],
               "foreign_script_total": agg["scripts"],
               "empty_outputs": agg["empty"],
               "prompts": len(TASKS)}
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
