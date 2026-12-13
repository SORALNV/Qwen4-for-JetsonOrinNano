import json, time, urllib.request, re

URL = "http://127.0.0.1:8081"
body = {"messages": [{"role": "user", "content":
          "日本の技術の将来について、端末上AIの観点から400字程度で述べてください。"}],
        "temperature": 0, "max_tokens": 640, "stream": False}
t0 = time.time()
req = urllib.request.Request(URL + "/v1/chat/completions",
                             json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=3600) as r:
    resp = json.load(r)
wall = time.time() - t0
u = resp.get("usage", {})
print(json.dumps({"wall_s": round(wall, 1),
                  "completion_tokens": u.get("completion_tokens"),
                  "prompt_tokens": u.get("prompt_tokens")}))

log = open("/home/jetson/orin-bench/llama-server.log", errors="ignore").read()
pe = re.findall(r"prompt eval time.*", log)
ev = re.findall(r"eval time.*", log)
print("\n".join(pe[-1:]))
print("\n".join(ev[-2:]))
