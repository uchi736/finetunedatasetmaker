# -*- coding: utf-8 -*-
"""学習コーパス corpus_v4.jsonl を組み立てる (2026-11-14)。原文の対象を「全部」にしたもの。

ユーザーの決定 (2026-11-14):
  - 「個人の検証なので全部含める」: 自社技報の残り、他社の技報 (三菱重工技報・日立評論の火力関連) も入れる
  - 「質は最後にチェック」: 取り込みの段階では質でふるわない。文字起こしの表と数式、記事でないページも入れる

corpus_v4 = corpus_v3 の材料 (corpus_v2 + 隣接 4 分野の技報 + 法令・通達の追加)
          + 文字起こしの全部 (corpus_v3 は文章のチャンクだけだった)
          + 自社技報の残り + 自社技報の記事でないもの
          + 三菱重工技報 + 日立評論
各チャンクに付ける欄 (最後の質のチェックと、権利の区分での絞り込みに使う):
  rights        public / own / third_party (台帳 data/rights/rights_by_doc.tsv から)
  tier          ボイラとの近さ。core / adjacent / other (目的はボイラ特化のモデルなので、層ごとに入れる・外すを比べられるようにする)
  origin        取り込んだファイル名
  ocr           文字起こし由来なら true (画像だけの通達。読み誤りを含む)
  non_article   記事でないもの (巻頭言・目次など) なら true
  old_ocr       日立評論の 2004 年以前の号なら true (紙面の画像に付けた OCR の文字層。読み誤りを含む)
台帳に無い doc が 1 つでもあれば止まる。corpus_v2.jsonl と corpus_v3.jsonl は変えない。

third_party を含むコーパスと、それを学習したモデルは、個人の検証に限って使う (data/rights/RIGHTS.md)。
業務や本番に使うコーパスは --rights public,own で作る。

使い方:
  python3 scripts/rights/build_rights_ledger.py
  python3 scripts/build_corpus_v4.py [--rights public,own,third_party] [--out data/output/domain_cpt_corpus/corpus_v4.jsonl]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "output" / "domain_cpt_corpus"
LEDGER = ROOT / "data" / "rights" / "rights_by_doc.tsv"
# (ファイル, 付ける欄, 無くてもよいか)
# tier はボイラとの近さ: core = ボイラ・火力の法令と技報、adjacent = 隣接 4 分野 (材料・鋳鍛造、資源エネルギー、環境、原子力)、
#                        other = それ以外の分野の自社技報 (DX・AI、産業機械、橋梁、船舶、航空、宇宙など)
PARTS = [
    ("corpus_v2.jsonl", {"tier": "core"}, False),
    ("corpus_v2_add_gihou.jsonl", {"tier": "adjacent"}, False),
    ("corpus_v2_add_regulation.jsonl", {"tier": "core"}, False),
    ("corpus_v2_add_regulation_ocr.jsonl", {"tier": "core", "ocr": True}, False),
    ("corpus_v2_add_gihou_rest.jsonl", {"tier": "other"}, False),
    ("corpus_v2_add_gihou_nonarticle.jsonl", {"tier": "other", "non_article": True}, True),
    ("corpus_v2_add_third_mhi.jsonl", {"tier": "core"}, False),
    ("corpus_v2_add_third_hitachi.jsonl", {"tier": "core"}, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rights", default="public,own,third_party", help="入れる区分 (カンマ区切り)")
    ap.add_argument("--out", default=str(D / "corpus_v4.jsonl"))
    a = ap.parse_args()
    allow = set(a.rights.split(","))

    ledger = {r["doc"]: r for r in csv.DictReader(open(LEDGER, encoding="utf-8"), delimiter="\t")}
    n, chars, docs = Counter(), defaultdict(int), defaultdict(set)
    missing, absent = set(), []
    with open(a.out, "w", encoding="utf-8") as out:
        for name, extra, optional in PARTS:
            if not (D / name).exists():
                if not optional:
                    raise SystemExit(f"材料が無い: {name}")
                absent.append(name)
                continue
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
                r.update(extra)
                m = re.match(r"^hitachi_(\d{4})_", r["doc"])
                if m and int(m.group(1)) <= 2004:
                    r["old_ocr"] = True
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                n[(name, led["区分"])] += 1
                chars[(name, led["区分"])] += len(r["text"])
                docs[(name, led["区分"])].add(r["doc"])
    if missing:
        Path(a.out).unlink()
        raise SystemExit(f"台帳に無い文書が {len(missing)} 件あるので止めた: {sorted(missing)[:5]}")
    for k in n:
        print(f"{k[0]:42} {k[1]:11} {len(docs[k]):4} 文書 {n[k]:5} チャンク {chars[k] / 1e4:7.1f} 万字")
    by = defaultdict(lambda: [0, 0])
    for k in n:
        by[k[1]][0] += n[k]
        by[k[1]][1] += chars[k]
    print("区分ごと: " + " / ".join(f"{k} {v[0]} チャンク {v[1] / 1e4:.0f} 万字" for k, v in by.items()))
    print(f"合計 {sum(len(v) for v in docs.values())} 文書 {sum(n.values())} チャンク {sum(chars.values()) / 1e4:.0f} 万字 → {a.out}")
    if absent:
        print("まだ無い材料 (飛ばした): " + ", ".join(absent))


if __name__ == "__main__":
    main()
