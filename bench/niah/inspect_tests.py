#!/usr/bin/env python3
import json, sys
tests = [json.loads(l) for l in open("tests.jsonl")]
for t in tests:
    c = t["messages"][0]["content"]
    print(t["id"], t["engine"], "n_paras=%d" % t["n_paras"],
          "maxtok=%d" % t["max_tokens"], "chars=%d" % len(c))
    if t["kind"] == "multi":
        print("  codes:", t["expect"]["codes"])
if len(sys.argv) > 1:
    tid = sys.argv[1]
    t = [x for x in tests if x["id"] == tid][0]
    c = t["messages"][0]["content"]
    print("--- head ---"); print(c[:500])
    print("--- tail ---"); print(c[-350:])
