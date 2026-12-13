#!/usr/bin/env python3
# eval_coding.py — 10個のPythonコーディング課題を LLM サーバーに出題し、
# 生成コードを実際に実行してアサート合格数で採点する。
# 使い方: python3 eval_coding.py --url http://127.0.0.1:8082 --tier q4km --out out.jsonl
import argparse, json, os, re, subprocess, sys, tempfile, urllib.request

TASKS = [
    {"id": "two_sum",
     "prompt": "Write a Python function `two_sum(nums, target)` that returns a list [i, j] (i < j) with the indices of the first pair of numbers in `nums` that adds up to `target`. Return only a single ```python code block.",
     "tests": ["assert two_sum([2,7,11,15], 9) == [0, 1]",
               "assert two_sum([3,2,4], 6) == [1, 2]",
               "assert two_sum([3,3], 6) == [0, 1]"]},
    {"id": "fizzbuzz",
     "prompt": "Write a Python function `fizzbuzz(n)` that returns a list of strings for 1..n: multiples of 15 as \"FizzBuzz\", of 3 as \"Fizz\", of 5 as \"Buzz\", otherwise the number as a string. Return only a single ```python code block.",
     "tests": ["assert fizzbuzz(5) == ['1','2','Fizz','4','Buzz']",
               "assert fizzbuzz(15)[-1] == 'FizzBuzz'",
               "assert len(fizzbuzz(100)) == 100"]},
    {"id": "is_palindrome",
     "prompt": "Write a Python function `is_palindrome(s)` that returns True if `s` is a palindrome ignoring case and all non-alphanumeric characters, else False. Return only a single ```python code block.",
     "tests": ["assert is_palindrome('A man, a plan, a canal: Panama') == True",
               "assert is_palindrome('race a car') == False",
               "assert is_palindrome('') == True"]},
    {"id": "count_vowels",
     "prompt": "Write a Python function `count_vowels(s)` that returns the number of vowels (a, e, i, o, u, case-insensitive) in `s`. Return only a single ```python code block.",
     "tests": ["assert count_vowels('Hello World') == 3",
               "assert count_vowels('AEIOU') == 5",
               "assert count_vowels('xyz') == 0"]},
    {"id": "flatten",
     "prompt": "Write a Python function `flatten(x)` that takes an arbitrarily nested list and returns a flat list of the non-list elements in order. Return only a single ```python code block.",
     "tests": ["assert flatten([1,[2,[3,[4]]]],) == [1,2,3,4]",
               "assert flatten([]) == []",
               "assert flatten([1,[2,[3,'a']],None]) == [1,3,'a',None]"]},
    {"id": "roman_to_int",
     "prompt": "Write a Python function `roman_to_int(s)` that converts a Roman numeral string (I, V, X, L, C, D, M) to an integer. Return only a single ```python code block.",
     "tests": ["assert roman_to_int('III') == 3",
               "assert roman_to_int('LVIII') == 58",
               "assert roman_to_int('MCMXCIV') == 1994"]},
    {"id": "binary_search",
     "prompt": "Write a Python function `binary_search(arr, x)` that returns the index of `x` in the sorted list `arr`, or -1 if absent. Return only a single ```python code block.",
     "tests": ["assert binary_search([1,3,5,7,9], 5) == 2",
               "assert binary_search([1,3,5,7,9], 4) == -1",
               "assert binary_search([], 1) == -1"]},
    {"id": "dedupe",
     "prompt": "Write a Python function `dedupe(items)` that removes duplicates from a list while preserving the first occurrence order. Return only a single ```python code block.",
     "tests": ["assert dedupe([1,2,2,3,1]) == [1,2,3]",
               "assert dedupe([]) == []",
               "assert dedupe(['a','a','a']) == ['a']"]},
    {"id": "levenshtein",
     "prompt": "Write a Python function `levenshtein(a, b)` that returns the Levenshtein edit distance between strings `a` and `b`. Return only a single ```python code block.",
     "tests": ["assert levenshtein('kitten','sitting') == 3",
               "assert levenshtein('','abc') == 3",
               "assert levenshtein('same','same') == 0"]},
    {"id": "word_freq",
     "prompt": "Write a Python function `top_words(text, k)` that splits `text` on whitespace, lowercases the words, and returns the k most frequent words as a list of (word, count) tuples, ties broken by first occurrence. Return only a single ```python code block.",
     "tests": ["assert top_words('a b a c b a', 2) == [('a',3),('b',2)]",
               "assert top_words('x x y', 1) == [('x',2)]",
               "assert top_words('', 3) == []"]},
]

CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def extract_code(resp: str) -> str:
    m = CODE_RE.search(resp)
    if m:
        return m.group(1)
    # コードブロックが無い場合は respond 全体（先頭の説明行を粗く落とす）
    lines = resp.strip().splitlines()
    return "\n".join(l for l in lines if not l.strip().startswith(("#", "```")))


def post_chat(url, prompt, max_tokens=900, timeout=600):
    body = {"messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0,
            "enable_thinking": False, "stream": False}
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_case(code, tests, workdir):
    """コード + テストをファイルに書いて実行。成功と、個別アサートの合格数を返す。"""
    path = os.path.join(workdir, "case.py")
    with open(path, "w") as f:
        f.write(code + "\n\n" + "\n".join(tests) + "\n")
    try:
        p = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=20, cwd=workdir)
        if p.returncode == 0:
            return True, len(tests), ""
        # 全体が失敗したら個別に数える
        passed = 0
        first_err = (p.stderr or "").strip().splitlines()[-1][:200] if p.stderr else ""
        for t in tests:
            with open(path, "w") as f:
                f.write(code + "\n\n" + t + "\n")
            q = subprocess.run([sys.executable, path], capture_output=True,
                               text=True, timeout=20, cwd=workdir)
            if q.returncode == 0:
                passed += 1
        return False, passed, first_err
    except subprocess.TimeoutExpired:
        return False, 0, "timeout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results, passed_n, assert_sum, assert_max = [], 0, 0, 0
    with tempfile.TemporaryDirectory() as workdir:
        for task in TASKS:
            try:
                resp = post_chat(args.url, task["prompt"])
                text = resp["choices"][0]["message"]["content"] or ""
            except Exception as e:
                results.append({"tier": args.tier, "id": task["id"],
                                "ok": False, "passed": 0, "of": len(task["tests"]),
                                "error": f"request: {e}"})
                continue
            code = extract_code(text)
            ok, passed, err = run_case(code, task["tests"], workdir)
            passed_n += ok
            assert_sum += passed
            assert_max += len(task["tests"])
            results.append({"tier": args.tier, "id": task["id"], "ok": ok,
                            "passed": passed, "of": len(task["tests"]),
                            "error": err, "response_chars": len(text),
                            "response": text[:4000]})
            status = "PASS" if ok else f"{passed}/{len(task['tests'])} partial"
            print(f"{task['id']}: {status}", flush=True)

    summary = {"tier": args.tier, "task_pass": passed_n, "tasks": len(TASKS),
               "assert_pass": assert_sum, "asserts": assert_max}
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
