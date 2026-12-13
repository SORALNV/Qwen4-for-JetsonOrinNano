#!/usr/bin/env python3
# gen_tests.py — 長文文脈評価テストセット生成（Needle-in-a-Haystack 型）
#
# 使い方:
#   1) orin-server を起動しておく (EFFORT=off, ctx 16384)
#   2) python3 gen_tests.py --url http://127.0.0.1:8082 --out tests.jsonl
#      → 各テストのプロンプトトークン数を orin-server に問い合わせて
#        目標長 (±3%) になるよう干し草の段落数を自動調整する。
#
# 出力 tests.jsonl の各行 = 1テスト。engine: "both" は両エンジンで実行。
import json
import random
import sys
import urllib.request

TOPICS = [
    "鉄道の運行", "地域の料理", "庭の手入れ", "気象観測", "郵便配達", "水道施設",
    "野球の記録", "氷上の滑走", "図書館の分類", "港の貨物", "炭鉱の歴史", "織物の製法",
    "学校教育", "橋の架け替え", "バスの路線", "祭りの運営", "田畑の区画", "漁船の整備",
    "気球の操縦", "天文台の観測", "製塩", "宿場町の記録", "電報の取扱", "測量",
    "果樹園の管理", "酪農", "パン焼き窯", "映画館の上映", "ラジオ放送", "写真の現像",
    "洋紙の輸入", "製材所", "瓦の製造", "陶器の窯元", "染色", "醤油の仕込み",
    "味噌の熟成", "茶の栽培", "養蜂", "蚕の飼育", "機織り", "畳の修理",
    "雪かきの記録", "河川の改修", "井戸の掘削", "防火水槽", "時計の修繕", "眼鏡の調整",
    "鋳物", "鍛冶", "建具の取り付け", "左官工事", "板金", "配管工事",
    "石炭の輸送", "石鹸の製造", "マッチの生産", "ガス灯の点検", "人力車の記録",
]

SENT_TEMPLATES = [
    "昨年度の報告によると、{topic}に関する調査は{num}件実施された。",
    "{topic}をめぐっては、{num}年ごとに方針が見直されることになっている。",
    "現場では{topic}の記録を{num}冊の簿冊にまとめて保管している。",
    "専門家は{topic}について、段階的な改善を{num}回にわたり提案した。",
    "地域の集会で{topic}が話題に上がり、{num}名が参加した。",
    "{topic}に関連した資料は{num}階の書庫に分類してある。",
    "今年度は{topic}の予算が前年比で{num}パーセント増加した。",
    "調査団は{topic}の現状を{num}日間かけて確認した。",
    "図書室には{topic}を主題とする書籍が{num}冊ほど並んでいる。",
    "{topic}の担当者は、次回の会議までに{num}ページの報告書を用意する。",
    "過去{num}回の振り返りで、{topic}の見直し案が出されている。",
    "{topic}については、{num}種類の手法が比較検討された。",
]

MULTI_ITEMS = [
    ("鍵", "玄関の棚"),
    ("封筒", "机の引き出し"),
    ("手帳", "本棚の裏"),
    ("定規", "金庫の中"),
    ("コイン", "傘立て"),
]
MULTI_DEPTHS = [0.15, 0.30, 0.50, 0.70, 0.85]
SINGLE_DEPTHS = {"single50": 0.50, "single90": 0.90}
APPLE_SENT = "ここで「りんご」という単語を記録しておく。"


def code(rng):
    return "%04X" % rng.randrange(0x10000)


def build_paras(n_paras, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n_paras):
        topic = TOPICS[(seed * 7 + i) % len(TOPICS)]
        sents = rng.sample(SENT_TEMPLATES, rng.randint(2, 3))
        text = "".join(
            s.format(topic=topic, num=rng.randint(3, 96)) for s in sents
        )
        out.append("（%d）%s" % (i + 1, text))
    return out


def insert_at(paras, frac, sentence):
    """段落リストの frac (%) 位置に sentence を独立挿入"""
    pos = max(1, int(len(paras) * frac))
    return paras[:pos] + [sentence] + paras[pos:]


def build_test(kind, ctx_target_tokens, n_paras, seed):
    rng = random.Random(seed)
    paras = build_paras(n_paras, seed)
    expect = {}
    if kind in ("single50", "single90"):
        c = code(rng)
        colors = ["赤", "青", "緑", "黄", "白"]
        color = colors[seed % len(colors)]
        needle = (
            "【重要な記録】図書館のロッカー%d番の中に%sのカードがあり、"
            "合言葉「%s」が記されている。" % (rng.randint(100, 999), color, c)
        )
        paras = insert_at(paras, SINGLE_DEPTHS[kind], needle)
        query = (
            "図書館のロッカーの中にある%sのカードに記された合言葉をそのまま答えてください。"
            "英数字を正確に、他には何も書かないでください。" % color
        )
        expect = {"code": c}
    elif kind == "multi":
        codes = []
        for (item, place), d in zip(MULTI_ITEMS, MULTI_DEPTHS):
            c = code(rng)
            codes.append(c)
            needle = (
                "【重要な記録】%sに保管されている%sには、合言葉「%s」が記されている。"
                % (place, item, c)
            )
            paras = insert_at(paras, d, needle)
        query = (
            "本文中に記された5つの合言葉をすべて列挙してください。"
            "鍵・封筒・手帳・定規・コインのそれぞれについて「鍵: XXXX」の形式で一行ずつ答え、"
            "それ以外は書かないでください。"
        )
        expect = {"codes": codes, "items": [i for i, _ in MULTI_ITEMS]}
    elif kind == "count":
        k = 9
        positions = [0.08, 0.17, 0.26, 0.38, 0.49, 0.60, 0.72, 0.81, 0.93]
        for p in positions:
            paras = insert_at(paras, p, APPLE_SENT)
        query = (
            "本文の中で「りんご」という単語は何回出現しますか？"
            "数字のみを答えてください。"
        )
        expect = {"count": k}
    elif kind == "essay":
        query = (
            "「日本の地方都市の未来」というテーマで、序論・本論・結論の三段構成の"
            "批評エッセイを書いてください。具体例を二つ以上挙げ、1200字程度で執筆してください。"
        )
        expect = {}
    else:
        raise ValueError(kind)
    content = "".join(paras) + "\n\n" + query if paras else query
    return {
        "kind": kind,
        "ctx_target": ctx_target_tokens,
        "n_paras": n_paras,
        "seed": seed,
        "messages": [{"role": "user", "content": content}],
        "expect": expect,
    }


MAX_TOKENS = {"single50": 48, "single90": 48, "multi": 220, "count": 32, "essay": 640}

# テスト計画: (id, kind, 目標プロンプトトークン数, engine)
PLAN = [
    ("essay",        "essay",    0,     "both"),
    ("multi_4096",   "multi",    3900,  "both"),
    ("count_4096",   "count",    3900,  "both"),
    ("multi_8192",   "multi",    7900,  "both"),
    ("count_8192",   "count",    7900,  "both"),
    ("single50_8192","single50", 7900,  "both"),
    ("single90_12288","single90",11900, "both"),
    ("multi_12288",  "multi",    11900, "both"),
    ("count_12288",  "count",    11900, "both"),
    ("single50_12288","single50",11900, "both"),
    ("multi_15360",  "multi",    14900, "both"),
]


# The original tests.jsonl was calibrated once, then adjusted by fix_tests.py.
# Keep its exact seeds, paragraph counts and metadata independent of hash randomization.
REFERENCE = {
    # id: (target, paragraphs, seed)
    "essay":          (    0,   0,   1312),
    "multi_4096":     ( 3900,  80, 483833),
    "count_4096":     ( 3900,  80, 297419),
    "multi_8192":     ( 7900, 172, 985199),
    "count_8192":     ( 7900, 159, 776379),
    "single50_8192":  ( 7900, 158, 621348),
    "single90_12288": (11700, 237, 63753),
    "multi_12288":    (11700, 237, 980843),
    "count_12288":    (11700, 234, 89409),
    "single50_12288": (11700, 234, 754899),
    "multi_15360":    (14900, 304, 543383),
}


def write_reference(path):
    with open(path, "w", encoding="utf-8") as out:
        for tid, (target, paragraphs, seed) in REFERENCE.items():
            kind = tid.split("_")[0]
            case = build_test(kind, target, paragraphs, seed)
            # Preserve the legacy tag for byte-for-byte reproduction. Use --engine
            # both in run_suite.py for the complete set on either 16K server.
            engine = "llama" if tid == "multi_15360" else "both"
            case.update(id=tid, engine=engine, max_tokens=MAX_TOKENS[kind])
            print(json.dumps(case, ensure_ascii=False), file=out)


def probe_tokens(url, test):
    body = {
        "messages": test["messages"],
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    return data["usage"]["prompt_tokens"]


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--out", default="tests.jsonl")
    ap.add_argument("--reference", action="store_true",
                    help="Recreate the fixed 11-case Jetson suite offline, without calibration")
    args = ap.parse_args()
    if args.reference:
        write_reference(args.out)
        return

    # 較正: multi_4096 を2つの段落数でプローブし、
    # (段落あたりトークン数 tp, 固定オーバーヘッド ov) を連立で解く。
    # 他のテストは線形外挿 (針・質問のオーバーヘッド差 ≈1% は許容、
    # 実トークン数は run_suite.py が usage として記録する)。
    seed0 = abs(hash("multi_4096")) % 10**6
    n_a, n_b = 50, 70
    pt_a = probe_tokens(args.url, build_test("multi", 3900, n_a, seed0))
    pt_b = probe_tokens(args.url, build_test("multi", 3900, n_b, seed0))
    tp = (pt_b - pt_a) / float(n_b - n_a)
    ov = pt_a - n_a * tp
    sys.stderr.write("[calib] tok/para=%.2f overhead=%.0f (probe %d/%d tok)\n"
                     % (tp, ov, pt_a, pt_b))

    with open(args.out, "w") as f:
        for tid, kind, target, engine in PLAN:
            if target == 0:
                t = build_test(kind, 0, 0, abs(hash(tid)) % 10**6)
            else:
                n_est = max(1, round((target - ov) / tp))
                t = build_test(kind, target, n_est, abs(hash(tid)) % 10**6)
                est = n_est * tp + ov
                if abs(est - target) > 0.03 * target:
                    sys.stderr.write("[calib] WARN %s est=%d target=%d\n"
                                     % (tid, int(est), target))
            t["id"], t["engine"] = tid, engine
            t["max_tokens"] = MAX_TOKENS[t["kind"]]
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    sys.stderr.write("[calib] wrote %s (%d tests)\n" % (args.out, len(PLAN)))


if __name__ == "__main__":
    main()
