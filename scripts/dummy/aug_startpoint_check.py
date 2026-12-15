#!/usr/bin/env python3
"""拡張データの期限の文に、原文に無い数え始め (起算点) が書き足されていないかを機械で拾う。

背景: チャンク 2189「算定書を審査に提出する期限は、7 稼働日以内とする」のように、原文が
数え始めを定めていない期限に対して、生成役が「照査の完了から 7 稼働日以内」と書き足す誤りが
試作で繰り返し出た。guards.verify は数値と条番号しか照合しないため、この型は通過する。

判定 (1 本ごと):
  1. 出力の文に「N 稼働日以内」などの期限があり、同じ値が原文にある
  2. 出力では、その値の直前に数え始めを示す語 (〜てから、〜の後、〜の日から数えて 等) がある
  3. 原文の側では、その値のある文・表の行・表頭・表の直前の 2 行に数え始めの語が無く、
     チャンク全体にも「〜から数える」「起点」「起算」の定めが無い
  4. 出力の文が「定めていない」などの打ち消しではない
3 を満たさない (原文が数え始めを定めている) ものは疑いに数えない。

使い方:
  python3 scripts/dummy/aug_startpoint_check.py \
      --src data/dummy_main_v3/corpus_md_fig.jsonl \
      --aug data/dummy_main_v3/aug/agent/s0/spa_agent.jsonl data/dummy_main_v3/aug/agent/s1/spa_agent.jsonl \
      --out-dir data/dummy_main_v3/aug_check_agent_startpoint
出力: <out-dir>/report.json (件数と疑いの一覧)。除外する鍵は人が読んで決める。
"""
import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path

Q = re.compile(r"(\d+(?:\.\d+)?)\s*(稼働日|営業日|暦日|日|か月|ヶ月|カ月|週間|時間)\s*(以内|前まで)")
STRONG = re.compile(
    r"(から数えて|から起算|を起点|起点は|起点と|起算し|起算日"
    r"|(?:受け|終え|完了し|出し|届い|行っ|判明し|見つけ|発見し|確認し|気づい|生じ|発生し|受領し|作成し|提出し)て?から"
    r"|(?:た|の)日から|翌日から|完了から|完了後|終了後|受領後|発生後|発見後|判明後"
    r"|(?:の|た)後(?:に|は)?、?\s*$|後\s*$)"
)
LOCAL = re.compile(r"(後|から|以降|翌日|起点|起算|開催の)")
RULE = re.compile(r"(から数え|起点|起算|の日から|た日から|翌日から)")
NEG = re.compile(
    r"(定めていない|定めていません|定めはない|定めがない|示していない|示されていない|書かれていない"
    r"|ではなく|読み取れない|わからない|分からない|記されていない|明示していない|明示されていない|触れていない)"
)


def norm(s):
    return unicodedata.normalize("NFKC", s)


def sents(t):
    return [s for s in re.split(r"(?<=[。\n])", t) if s.strip()]


def src_context(st, q):
    """値 q のある原文の文。表の行なら、表頭と表の直前 2 行 (表の題・注) も含める。"""
    lines = st.split("\n")
    ctx = []
    for i, x in enumerate(lines):
        if not q.search(x):
            continue
        if x.strip().startswith("|"):
            j = i
            while j > 0 and lines[j - 1].strip().startswith("|"):
                j -= 1
            ctx += [x, lines[j]] + lines[max(0, j - 2):j]
        else:
            ctx += [s for s in sents(x) if q.search(s)]
    return ctx


def check(out, st):
    """疑いの文と原文の該当行を返す。無ければ None。at_risk は「原文が数え始めを定めていない期限」を含むか。"""
    at_risk = False
    hit = None
    rule = bool(RULE.search(st))
    for s in sents(out):
        for m in Q.finditer(s):
            q = re.compile(r"(?<![\d.])" + re.escape(m.group(1)) + r"\s*" + re.escape(m.group(2)))
            ctx = src_context(st, q)
            if not ctx or rule or any(LOCAL.search(c) for c in ctx):
                continue
            at_risk = True
            if hit or NEG.search(s):
                continue
            if STRONG.search(s[max(0, m.start() - 22):m.start()]):
                hit = (s.strip(), ctx[0].strip())
    return hit, at_risk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--aug", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    src = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    total = risk = 0
    flagged = []
    per_file = collections.Counter()
    for p in a.aug:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            total += 1
            hit, at_risk = check(norm(r["text"]), norm(src[r["src_idx"]]["text"]))
            risk += at_risk
            if hit:
                per_file[p] += 1
                flagged.append({"file": p, "key": r["key"], "kind": r.get("kind"), "doc": r.get("doc"),
                                "output": hit[0], "source": hit[1]})
    rep = {
        "total": total,
        "at_risk": risk,
        "flagged": len(flagged),
        "flagged_rate_total": round(len(flagged) / total, 6) if total else None,
        "flagged_rate_at_risk": round(len(flagged) / risk, 6) if risk else None,
        "flagged_chunks": len({f["key"].split("|")[0] for f in flagged}),
        "per_file": dict(per_file),
        "items": flagged,
    }
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"全体 {total} 本 / 数え始めの定めが無い期限を含む {risk} 本 / 疑い {len(flagged)} 本 "
          f"({len(flagged) / total:.3%}, 対象内 {len(flagged) / risk:.2%})" if risk else f"全体 {total} 本 / 対象なし")
    for f in flagged:
        print(f"[{Path(f['file']).parent.name} {f['key']}] {f['output'][:120]}\n      原文: {f['source'][:100]}")


if __name__ == "__main__":
    main()
