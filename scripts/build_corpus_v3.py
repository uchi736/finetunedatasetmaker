# -*- coding: utf-8 -*-
"""学習コーパス corpus_v3.jsonl を組み立てる (2026-11-14)。

corpus_v3 = corpus_v2 (法令 20・技報 138)
          + corpus_v2_add_gihou (自社技報の隣接 4 分野 235 本)
          + corpus_v2_add_regulation (文字層のある法令・通達 4 本)
          + corpus_v2_add_regulation_ocr_text (画像だけの通達 10 本の文字起こしのうち文章のチャンク)
各チャンクに権利の欄を付ける (台帳 data/rights/rights_by_doc.tsv から):
  rights        public / own / third_party
  origin        取り込んだファイル名 (corpus_v2.jsonl など)
  ocr           文字起こし由来なら true
台帳に無い doc が 1 つでもあれば止まる (区分の分からない文書を学習に入れないため)。
--rights で区分を絞れる (例: --rights public で法令・通達だけ)。

corpus_v2.jsonl 自体は変えない (run_spa.py などが参照しているため)。

使い方:
  python3 scripts/rights/build_rights_ledger.py   # 先に台帳を作る
  python3 scripts/build_corpus_v3.py [--rights public,own] [--out data/output/domain_cpt_corpus/corpus_v3.jsonl]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "output" / "domain_cpt_corpus"
LEDGER = ROOT / "data" / "rights" / "rights_by_doc.tsv"
PARTS = [
    ("corpus_v2.jsonl", False),
    ("corpus_v2_add_gihou.jsonl", False),
    ("corpus_v2_add_regulation.jsonl", False),
    ("corpus_v2_add_regulation_ocr_text.jsonl", True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rights", default="public,own", help="入れる区分 (カンマ区切り)")
    ap.add_argument("--out", default=str(D / "corpus_v3.jsonl"))
    a = ap.parse_args()
    allow = set(a.rights.split(","))

    ledger = {r["doc"]: r for r in csv.DictReader(open(LEDGER, encoding="utf-8"), delimiter="\t")}
    n = Counter()
    chars = defaultdict(int)
    missing = set()
    with open(a.out, "w", encoding="utf-8") as out:
        for name, ocr in PARTS:
            for line in open(D / name, encoding="utf-8"):
                r = json.loads(line)
                led = ledger.get(r["doc"])
                if led is None:
                    missing.add(r["doc"])
                    continue
                if led["区分"] not in allow:
                    continue
                r["rights"] = led["区分"]
                r["origin"] = name
                if ocr:
                    r["ocr"] = True
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                n[(name, led["区分"])] += 1
                chars[(name, led["区分"])] += len(r["text"])
    if missing:
        Path(a.out).unlink()
        raise SystemExit(f"台帳に無い文書が {len(missing)} 件あるので止めた: {sorted(missing)[:5]}")
    for k in n:
        print(f"{k[0]:42} {k[1]:6} {n[k]:5} チャンク {chars[k]:>9,} 字")
    print(f"合計 {sum(n.values())} チャンク {sum(chars.values()):,} 字 → {a.out}")


if __name__ == "__main__":
    main()
