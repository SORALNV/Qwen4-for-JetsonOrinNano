#!/usr/bin/env python3
# essay_regen.py — essay 1本を max_tokens 2048 (全エンジン共通) で生成し jsonl に保存する。
# 使い方: python3 essay_regen.py --url http://127.0.0.1:8082 --engine orin --out out.jsonl
import argparse, json, time, urllib.request

PROMPT = "「日本の地方都市の未来」というテーマで、序論・本論・結論の三段構成の批評エッセイを書いてください。具体例を二つ以上挙げ、1200字程度で執筆してください。"


def post_chat(url, max_tokens, timeout=3600):
    body = {"messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens, "temperature": 0,
            "enable_thinking": False, "stream": False}
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    return resp, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    resp, wall = post_chat(args.url, args.max_tokens)
    ch = resp["choices"][0]
    text = ch["message"]["content"] or ""
    u = resp.get("usage", {})
    row = {"id": "essay16", "engine": args.engine, "max_tokens": args.max_tokens,
           "finish_reason": ch.get("finish_reason"),
           "completion_tokens": u.get("completion_tokens"),
           "wall_s": round(wall, 1), "text": text}
    with open(args.out, "w") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"essay16 {args.engine}: finish={ch.get('finish_reason')} "
          f"tokens={u.get('completion_tokens')} chars={len(text)} wall={wall:.0f}s")


if __name__ == "__main__":
    main()
