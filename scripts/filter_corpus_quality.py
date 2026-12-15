# -*- coding: utf-8 -*-
"""corpus_v4.jsonl に最後の質の点検をかけ、学習に使う corpus_v4_clean.jsonl を作る (2026-11-15)。

取り込みの段階では質でふるわず全部入れた (ユーザーの決定「質は最後にチェック」)。ここでまとめてふるう。
corpus_v4.jsonl は変えない。外したチャンクは理由つきで corpus_v4_dropped.jsonl に残すので、基準を変えてやり直せる。

基準 (上から順に当て、最初に当たった理由で外す)。--keep で理由の名前を挙げると、その基準を当てない:
  old_ocr      日立評論の 2004 年以前の号。紙面の画像に付けた文字層で、数値や用語が壊れている
               (1990 年の号でも「70万kW」が「70ソテkW」になる。出来栄えの確認ページ MPHGmTnzFp2iQX8edsJ8B4)
  ocr_table    通達の文字起こしのうち、表・数式・読めない字の多いチャンク
               (表 = guards.is_table_chunk、数式の記号が 5% 超、標準の文字集合に無い字が 1% 超)
  non_article  記事でないもの (巻頭言・挨拶文)。技術の内容ではない
  notice       定型の案内文だけのチャンク (「技報をご覧頂きありがとうございます」)
  tiny         本文が 40 字に満たないチャンク (題や著者名だけ)
  duplicate    本文がほかのチャンクと同じもの

外さないもの: 自社技報・三菱重工技報の表 (原文として残す。書き換えの対象からは guards.skip_reason が外す)。
行の単位の掃除 (脚注・図の中の文字・ふりがなの割り込み) は、ここでは行わない。

使い方:
  python3 scripts/filter_corpus_quality.py [--keep old_ocr,non_article] [--src ...] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "output" / "domain_cpt_corpus"
sys.path.insert(0, str(ROOT / "scripts" / "augment"))
import guards  # noqa: E402

NOTICE = "技報をご覧頂きありがとうございます"
RULES = ["old_ocr", "ocr_table", "non_article", "notice", "tiny", "duplicate"]


def body(text: str) -> str:
    return text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text


def tex(t: str) -> float:
    return sum(t.count(c) for c in "\\{}$_^") / max(1, len(t))


def non_jis(t: str) -> float:
    cs = [c for c in t if not c.isspace()]
    bad = 0
    for c in cs:
        try:
            c.encode("cp932")
        except UnicodeEncodeError:
            bad += 1
    return bad / max(1, len(cs))


def reason(r: dict, seen: set, keep: set) -> str | None:
    b = body(r["text"]).strip()
    if "old_ocr" not in keep and r.get("old_ocr"):
        return "old_ocr"
    if "ocr_table" not in keep and r.get("ocr") and (guards.is_table_chunk(b) or tex(b) > 0.05 or non_jis(b) > 0.01):
        return "ocr_table"
    if "non_article" not in keep and r.get("non_article"):
        return "non_article"
    if "notice" not in keep and NOTICE in b and len(b) < 260:
        return "notice"
    if "tiny" not in keep and len(b) < 40:
        return "tiny"
    if "duplicate" not in keep:
        if b in seen:
            return "duplicate"
        seen.add(b)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(D / "corpus_v4.jsonl"))
    ap.add_argument("--out", default=str(D / "corpus_v4_clean.jsonl"))
    ap.add_argument("--keep", default="", help="当てない基準 (カンマ区切り): " + ", ".join(RULES))
    a = ap.parse_args()
    keep = {x for x in a.keep.split(",") if x}
    assert keep <= set(RULES), f"知らない基準: {keep - set(RULES)}"

    seen: set = set()
    n, chars = Counter(), defaultdict(int)
    by_src = defaultdict(lambda: [0, 0, 0, 0])          # 元のチャンク, 元の字, 残るチャンク, 残る字
    dropped_path = Path(a.out).with_name(Path(a.out).stem.replace("_clean", "") + "_dropped.jsonl")
    with open(a.out, "w", encoding="utf-8") as out, open(dropped_path, "w", encoding="utf-8") as drop:
        for line in open(a.src, encoding="utf-8"):
            r = json.loads(line)
            why = reason(r, seen, keep)
            s = by_src[(r["origin"], r["rights"])]
            s[0] += 1
            s[1] += len(r["text"])
            if why:
                n[why] += 1
                chars[why] += len(r["text"])
                r["dropped"] = why
                drop.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                s[2] += 1
                s[3] += len(r["text"])
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = [sum(v[i] for v in by_src.values()) for i in range(4)]
    print("外した理由ごと:")
    for k in RULES:
        if k in keep:
            print(f"  {k:12} (当てない)")
        else:
            print(f"  {k:12} {n[k]:5} チャンク {chars[k] / 1e4:6.1f} 万字")
    print("材料ごと (元 → 残り):")
    for (origin, rights), v in by_src.items():
        print(f"  {origin:42} {rights:11} {v[0]:5} → {v[2]:5} チャンク  {v[1] / 1e4:6.1f} → {v[3] / 1e4:6.1f} 万字")
    print(f"合計 {tot[0]} → {tot[2]} チャンク  {tot[1] / 1e4:.0f} → {tot[3] / 1e4:.0f} 万字  → {a.out}")
    print(f"外したチャンクの控え: {dropped_path}")


if __name__ == "__main__":
    main()
