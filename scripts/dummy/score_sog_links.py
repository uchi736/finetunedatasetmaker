#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の参照リンク (scripts/augment/sog_links.py) を、架空の社内規程の台帳と照合して採点する (2026-12-20)。

台帳の参照・代えて適用・差し替えの項の組を正解とする。合否の基準は実装の前に決めた: 適合率 95% 以上、再現率 95% 以上、
節番号の読み替えで消えるリンクが無いこと。基準に届かなければ終了コード 1 で終わる。

  docker run --rm --memory=4g --network none -v "$PWD:$PWD:ro" -w "$PWD" cpt-pipeline-corpus:dev python3 scripts/dummy/score_sog_links.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/augment"), str(ROOT / "scripts/dummy")]
import sog_links as L  # noqa: E402
import sog_path_check as K  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "data/dummy_main_v3"))
    a = ap.parse_args()
    D = Path(a.data)
    C = L.load_corpus(D / "corpus_md_fig.jsonl")
    held = L.load_holdout(D / "holdout_docs.txt", {c["doc"] for c in C})   # 空白を含む文書 ID も 1 文書として読む
    doc_pairs, gold, _ = K.load_links(D)
    docs = {c["doc"] for c in C} - held
    gold = {p for p in gold if all(d in docs for d, _ in p)}
    out, links = {}, {}
    for name, mark in (("規則のまま", False), ("節番号を読み替え", True)):
        t = time.time()
        g = L.build(C, held, mark)
        pairs = [(p["a"], p["b"]) for p in g["pairs"]]
        _, n_ok, hit = K.score_pairs(pairs, C, doc_pairs, gold)
        links[mark] = set(g["links"])
        out[name] = {"チャンク": len(g["idx"]), "文書": g["docs"], "読み替え": g["marked"], "組": len(pairs), "正解の組": len(gold),
                     "適合率": round(n_ok / len(pairs), 4), "再現率": round(len(hit) / len(gold), 4), "参照でつながるチャンク": g["covered"],
                     "結べなかった参照": len(g["unresolved"]), "文書だけの参照": g["document_only"], "手元に無い文書への参照": g["external"],
                     "秒": round(time.time() - t, 1)}
    r, lost = out["節番号を読み替え"], links[False] - links[True]
    checks = {"写しの同一性": L.rules_info()["unchanged"], "適合率 95% 以上": r["適合率"] >= .95, "再現率 95% 以上": r["再現率"] >= .95,
              "読み替えで消えるリンクが無い": not lost}
    print(json.dumps({"結果": out, "読み替えで消えたリンク": len(lost), "合否": checks}, ensure_ascii=False, indent=1))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
