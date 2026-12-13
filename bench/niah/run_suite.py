#!/usr/bin/env python3
# run_suite.py — tests.jsonl を指定サーバーに対して逐次実行し、採点して results に追記する。
#
# 使い方:
#   python3 run_suite.py --url http://127.0.0.1:8082 --tests tests.jsonl \
#        --out results_orin.jsonl --engine both
#   python3 run_suite.py --url http://127.0.0.1:8081 --tests tests.jsonl \
#        --out results_llama.jsonl --engine llama --llama-log /home/jetson/niah/llama-server.log
#
# --engine: 実行するテストの engine フィールド (both|llama|orin)
# orin エンジン時は各リクエスト後に /metrics を取得して TTFT/prefill/gen tps を記録。
# llama エンジン時は llama-server のログから "prompt eval time" / "eval time" を抽出。
import argparse
import json
import os
import re
import sys
import time
import urllib.request


def post_chat(url, messages, max_tokens, timeout):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "enable_thinking": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get_metrics(url):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}


PE_RE = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")
EV_RE = re.compile(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens")


def parse_llama_timings(log_path, start_off):
    """ログの start_off 以降から最後の prompt eval / eval time 行を抽出"""
    out = {"prefill_ms": None, "prefill_tok": None, "gen_ms": None, "gen_tok": None}
    try:
        with open(log_path, "rb") as f:
            f.seek(start_off)
            data = f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return out
    m = None
    for m in PE_RE.finditer(data):
        out["prefill_ms"], out["prefill_tok"] = float(m.group(1)), int(m.group(2))
    m = None
    for m in EV_RE.finditer(data):
        out["gen_ms"], out["gen_tok"] = float(m.group(1)), int(m.group(2))
    return out


def score(test, text):
    kind = test["kind"]
    up = text.upper()
    if kind in ("single50", "single90"):
        return 1.0 if test["expect"]["code"] in up else 0.0
    if kind == "multi":
        codes = test["expect"]["codes"]
        return sum(1 for c in codes if c in up) / float(len(codes))
    if kind == "count":
        m = re.search(r"\d+", text)
        if not m:
            return 0.0
        n = int(m.group())
        k = test["expect"]["count"]
        return 1.0 if n == k else (0.5 if abs(n - k) == 1 else 0.0)
    return None  # essay: 採点なし (テキスト保存のみ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tests", default="tests.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="both",
                    help="both|llama|orin: 実行対象の engine フィールド")
    ap.add_argument("--ids", default=None, help="カンマ区切りのテストid抽出指定")
    ap.add_argument("--timeout", type=int, default=18000)
    ap.add_argument("--llama-log", default=None)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    tests = [json.loads(l) for l in open(args.tests) if l.strip()]
    if args.ids:
        keep = set(args.ids.split(","))
        tests = [t for t in tests if t["id"] in keep]
    run = [t for t in tests if args.engine == "both" or t["engine"] in (args.engine, "both")]

    mode = "a" if args.append else "w"
    done_ids = set()
    if args.append:
        try:
            for l in open(args.out):
                row = json.loads(l)
                if "error" not in row:
                    done_ids.add(row["id"])
        except FileNotFoundError:
            pass
        run = [t for t in run if t["id"] not in done_ids]

    fout = open(args.out, mode)
    for t in run:
        log_off = 0
        if args.llama_log:
            try:
                log_off = os.path.getsize(args.llama_log)
            except FileNotFoundError:
                pass
        t0 = time.time()
        try:
            resp = post_chat(args.url, t["messages"], t["max_tokens"], args.timeout)
        except Exception as e:
            rec = {"id": t["id"], "error": str(e), "wall_s": time.time() - t0}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            sys.stderr.write("[run] %s ERROR %s\n" % (t["id"], e))
            continue
        wall = time.time() - t0
        content = ""
        ch = resp.get("choices") or []
        if ch:
            msg = ch[0].get("message") or {}
            content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        rec = {
            "id": t["id"],
            "kind": t["kind"],
            "score": score(t, content),
            "wall_s": round(wall, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
        if args.llama_log:
            time.sleep(1)
            tm = parse_llama_timings(args.llama_log, log_off)
            if tm["prefill_ms"]:
                rec["prefill_tps"] = round(tm["prefill_tok"] / (tm["prefill_ms"] / 1000.0), 2)
            if tm["gen_ms"]:
                rec["gen_tps"] = round(tm["gen_tok"] / (tm["gen_ms"] / 1000.0), 2)
        else:
            m = get_metrics(args.url)
            rec["ttft_ms"] = m.get("ttft_ms")
            rec["prefill_tps"] = m.get("prefill_tps")
            rec["gen_tps"] = m.get("gen_tps")
            rec["cached_tokens"] = m.get("cached_tokens")
            rec["new_prefill_tokens"] = m.get("new_prefill_tokens")
        if t["kind"] == "essay":
            rec["text"] = content
        else:
            rec["answer"] = content[:400]
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        sys.stderr.write(
            "[run] %-16s score=%s wall=%.0fs ptok=%s\n"
            % (t["id"], rec["score"], wall, rec["prompt_tokens"]))
    fout.close()
    sys.stderr.write("[run] done → %s\n" % args.out)


if __name__ == "__main__":
    main()
