import json, sys, time, urllib.request

URL = "http://127.0.0.1:8082"
tests = [json.loads(l) for l in open("bench/niah/tests.jsonl")]
case = next(t for t in tests if t["id"] == "multi_15360")
body = {"messages": case["messages"], "temperature": 0,
        "max_tokens": case["max_tokens"], "enable_thinking": False}
t0 = time.time()
req = urllib.request.Request(URL + "/v1/chat/completions",
                             json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    resp = json.load(r)
ans = resp["choices"][0]["message"]["content"]
codes = case["expect"]["codes"]
found = [c for c in codes if c in ans]
u = resp.get("usage", {})
print(json.dumps({"wall_s": round(time.time()-t0, 1), "expected": codes,
                  "found": found, "all_found": len(found) == len(codes),
                  "prompt_tokens": u.get("prompt_tokens"),
                  "completion_tokens": u.get("completion_tokens")}, ensure_ascii=False))
print("ANSWER:", ans[:400])
