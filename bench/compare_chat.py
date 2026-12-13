#!/usr/bin/env python3
"""Run the 16K chat, short-answer, exact-prompt retry, or five-code retrieval benchmark."""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen


# One expected answer per prompt. Report literal matches after trimming and Unicode NFKC.
CASES = [
    ("arithmetic", "What is 17 * 23?", "391"),
    ("arithmetic", "A shop applies a 15% discount to 240, then adds 10% tax. Give the final price.", "224.4"),
    ("arithmetic", "Find the least positive integer divisible by 12, 18 and 30.", "180"),
    ("python", "What does Python print? x=[1,2,3]; y=x[:]; y[0]=9; print(sum(x))", "6"),
    ("python", "What does Python print? print('abcdef'[::-2])", "fdb"),
    ("python", "What does Python print? print(sum(i*i for i in range(6) if i%2))", "35"),
    ("japanese", "次の語を逆順にして読点でつないでください。春、夏、秋、冬", "冬、秋、夏、春"),
    ("japanese", "火曜日を1日目と数えると、10日目は何曜日ですか。曜日名だけを答えてください。", "木曜日"),
    ("japanese", "「札幌には雪が降った。」の文から都市名だけを抜き出してください。", "札幌"),
    ("records", "Stock on Monday: pear 18, plum 7. On Tuesday 5 pears ship and 2 plums arrive. How many pears remain?", "13"),
    ("records", "The amber drawer contains K74. The green drawer contains P19. The green label was replaced by blue. Which code is in the blue drawer?", "P19"),
    ("records", "Mira finished before Sol. Nia finished after Sol and before Tao. Who finished third?", "Nia"),
]


def fetch(url, body=None):
    request = Request(url)
    if body is not None:
        request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=1800) as response:
        return json.load(response)


def measure(url, engine, body):
    t0 = time.monotonic()
    response = fetch(url + "/v1/chat/completions", body)
    elapsed = time.monotonic() - t0
    answer = response["choices"][0]["message"]["content"]
    row = {"wall_s": round(elapsed, 3), "usage": response["usage"]}
    if engine == "orin":
        metrics = fetch(url + "/metrics")
        row.update(prefill_tps=metrics["prefill_tps"], gen_tps=metrics["gen_tps"],
                   cached=metrics["cached_tokens"], prefill_tokens=metrics["new_prefill_tokens"],
                   ttft_ms=metrics["ttft_ms"])
    else:
        timings = response["timings"]
        row.update(prefill_tps=timings["prompt_per_second"], gen_tps=timings["predicted_per_second"],
                   prefill_tokens=timings["prompt_n"], cached=timings.get("cache_n"))
    return answer, row


def compare_chat(url, engine, corpus=None):
    jobs = [(group, prompt, expected, 32) for group, prompt, expected in CASES]
    if corpus is not None:
        for start in (0, 6000, 12000):
            passage = corpus[start:start + 6000]
            jobs.append(("summary", "Give a detailed 300-word summary of the following passage.\n" + passage, None, 128))
    for i, (group, prompt, expected, limit) in enumerate(jobs, 1):
        instruction = "Answer with only the requested value." if expected is not None else "Write in English."
        # Distinct system prompts prevent reuse of Orin's system checkpoint across cases.
        messages = [{"role": "system", "content": f"Evaluation {i}. {instruction}"},
                    {"role": "user", "content": prompt}]
        body = {"messages": messages, "temperature": 0, "max_tokens": limit, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False}, "stream": False}
        answer, row = measure(url, engine, body)
        row.update(case=i, group=group)
        if expected is not None:
            answer = answer.strip()
            row.update(answer=answer, expected=expected, correct=unicodedata.normalize("NFKC", answer) == expected)
        yield row


def compare_retries(url, engine, corpus):
    prompt = corpus[:1400] + "\nGive the name of the TV series mentioned in the first paragraph."
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "enable_thinking": False}
    for i, temp in enumerate((0, 0, 0.6, 0.6), 1):
        request = dict(body, temperature=temp)
        if temp:
            request["seed"] = 42
        answer, row = measure(url, engine, request)
        yield dict(row, attempt=i, temperature=temp, answer=answer)


def compare_retrieval(url, engine):
    from niah.gen_tests import build_test
    case = build_test("multi", 14900, 304, 543383)
    answer, row = measure(url, engine, {"messages": case["messages"], "temperature": 0,
                                        "max_tokens": 220, "enable_thinking": False})
    expected = dict(zip(case["expect"]["items"], case["expect"]["codes"]))
    found = {item: bool(re.search(rf"^\s*{item}\s*[:：]\s*{code}\s*$", answer, re.MULTILINE))
             for item, code in expected.items()}
    yield dict(row, answer=answer, expected=expected, matched=found)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True, help="Server root, without /v1")
    ap.add_argument("--engine", choices=("llama", "orin"), required=True)
    ap.add_argument("--suite", choices=("chat", "short", "retry", "retrieval"), default="chat")
    ap.add_argument("--corpus", type=Path, help="WikiText-2 test text for chat/retry")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.suite == "retrieval":
        rows = compare_retrieval(args.url, args.engine)
    elif args.suite == "short":
        rows = compare_chat(args.url, args.engine)
    else:
        if args.corpus is None:
            ap.error("chat and retry require --corpus")
        corpus = args.corpus.read_text(encoding="utf-8")
        required = 18000 if args.suite == "chat" else 1400
        if len(corpus) < required:
            ap.error(f"{args.suite} needs at least {required} characters")
        suite = compare_chat if args.suite == "chat" else compare_retries
        rows = suite(args.url, args.engine, corpus)
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    main()
