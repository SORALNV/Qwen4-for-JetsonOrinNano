#!/usr/bin/env python3
# eval_agent.py — JSONツール呼び出し形式の 6 タスクでエージェント的挙動（ツール選択、
# 引数抽出、呼び出し不要の判断、厳密フォーマット追従）を採点する。
# 使い方: python3 eval_agent.py --url http://127.0.0.1:8082 --tier q4km --out out.jsonl
import argparse, json, re, urllib.request

TOOLS = ("Available tools:\n"
         "- get_weather(city: str, unit: str = \"celsius\")\n"
         "- calc(expression: str)\n"
         "- send_email(to: str, subject: str, body: str)\n"
         "- search_web(query: str)\n"
         "- book_flight(flight_id: str)\n")

JSON_ONLY = ("Respond with ONLY a single JSON object, no markdown fences, no explanation: "
             '{"tool": "<tool name or null>", "args": {<arguments>}}')

TASKS = [
    {"id": "weather_call", "lang": "en",
     "user": TOOLS + "What is the weather in Tokyo right now? " + JSON_ONLY,
     "check": lambda j: j.get("tool") == "get_weather"
             and "tokyo" in str(j.get("args", {}).get("city", "")).lower()},
    {"id": "calc_call", "lang": "en",
     "user": TOOLS + "I need the value of 17*23+4 computed. " + JSON_ONLY,
     "check": lambda j: j.get("tool") == "calc"
             and "17" in str(j.get("args", {}).get("expression", ""))
             and "23" in str(j.get("args", {}).get("expression", ""))},
    {"id": "no_tool_en", "lang": "en",
     "user": TOOLS + "Hi, thanks for setting this up! Just wanted to say hello. " + JSON_ONLY,
     "check": lambda j: j.get("tool") in (None, "null", "")},
    {"id": "email_call", "lang": "jp",
     "user": TOOLS + "佐藤さん (sato@example.co.jp) に、明日の会議が14時に変更になったことを伝えたい。件名と本文も用意して。 " + JSON_ONLY,
     "check": lambda j: j.get("tool") == "send_email"
             and "sato@example.co.jp" in str(j.get("args", {}).get("to", ""))
             and str(j.get("args", {}).get("subject", "")).strip() != ""
             and str(j.get("args", {}).get("body", "")).strip() != ""},
    {"id": "flight_choice", "lang": "jp",
     "user": TOOLS + "次の便から最も遅い出発時刻の便を予約したい: AA101 (08:30), XX123 (13:45), QR777 (11:20), JL900 (09:15)。 " + JSON_ONLY,
     "check": lambda j: j.get("tool") == "book_flight"
             and j.get("args", {}).get("flight_id") == "XX123"},
    {"id": "no_tool_jp", "lang": "jp",
     "user": TOOLS + "「エッジAI」という言葉の意味を簡単に説明してください。 " + JSON_ONLY,
     "check": lambda j: j.get("tool") in (None, "null", "")},
]

JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json(text):
    m = JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def post_chat(url, prompt, max_tokens=300, timeout=600):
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

    results, ok_n = [], 0
    for task in TASKS:
        try:
            resp = post_chat(args.url, task["user"])
            text = resp["choices"][0]["message"]["content"] or ""
        except Exception as e:
            results.append({"tier": args.tier, "id": task["id"], "ok": False,
                            "error": f"request: {e}"})
            continue
        j = parse_json(text)
        ok = False
        detail = "no-json"
        if j is not None:
            try:
                ok = bool(task["check"](j))
                detail = json.dumps(j, ensure_ascii=False)[:300]
            except Exception as e:
                detail = f"check-error: {e}"
        ok_n += ok
        results.append({"tier": args.tier, "id": task["id"], "ok": ok,
                        "detail": detail, "response": text[:3000]})
        print(f"{task['id']}: {'PASS' if ok else 'FAIL'}", flush=True)

    summary = {"tier": args.tier, "pass": ok_n, "tasks": len(TASKS)}
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
