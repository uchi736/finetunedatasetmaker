# -*- coding: utf-8 -*-
"""法令コレクションをドメイン純化する（ボイラ・圧力容器特化CPT用）。

汎用法令（労働安全衛生規則など）を丸ごと入れるとドメイン信号が希釈されるため、
密度ティアで扱いを分ける:
  - 核(直結)文書 : 丸ごと採用（構造規格・安全規則・火技解釈・容器則 等）
  - 汎用文書     : 条(第N条)単位に分割し、ドメイン語を含む条のみ残す
                   （核文書が参照する特定条文を救いつつ、無関係条を除去）

入力 : data/input/boiler_regulations/text/*.txt（丸ごと版）
出力 : data/input/boiler_regulations/text_domain/*.txt（純化版）
       data/input/boiler_regulations/catalog_domain.tsv（純化台帳）

使い方: python scripts/analyze/purify_regulations.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "input" / "boiler_regulations"
SRC = BASE / "text"
DST = BASE / "text_domain"
CATALOG = BASE / "catalog_domain.tsv"

# ボイラ・圧力容器ドメインの中核語（条フィルタの判定に使用）
DOMAIN_TERMS = [
    "ボイラ", "圧力容器", "過熱器", "節炭器", "エコノマイザ", "火炉", "バーナ",
    "燃焼", "蒸気", "給水", "安全弁", "逃がし弁", "胴", "鏡板", "管板", "伝熱",
    "溶接", "継手", "許容応力", "最高使用圧力", "水圧試験", "附属品", "管寄せ",
    "スタッド", "第一種圧力容器", "微粉炭", "火力", "耐圧", "肉厚", "クリープ", "応力",
]
PAT = re.compile("|".join(map(re.escape, DOMAIN_TERMS)))

# 合計から除外（旧版・画像PDF・未取得プレースホルダ）
EXCLUDE = {"09_kagi_kaishaku", "07_tsutatsu_0430004", "35_heiyou_boiler", "12_kagi_komoku"}

# Tier A: 丸ごと採用（密度が高い or 本質的にドメイン文書）
FULL_KEEP = {
    "03_boiler_kouzou", "04_atsuyoki_kouzou", "34_yousetu_kaisyaku", "02_boiler_anzen",
    "05_kogata_boiler_kouzou", "45_tokutei_setsubi", "08_kagi_shorei",
    "09_kagi_kaishaku_240315", "14_youki_hoan",
}

# 条を切り出す。行頭の「第N条」のみを境界にする（条文中の内部参照
# 「第32条の規定により」等では分割しないよう、直前の改行を必須にする）。
ART_SPLIT = re.compile(r"(?=\n第[〇0-9０-９一二三四五六七八九十百千]+条)")


def filter_by_article(text: str) -> tuple[str, int, int]:
    """条単位に分割し、ドメイン語を含む条のみ連結して返す。"""
    arts = ART_SPLIT.split(text)
    # 先頭の前文（題名・目次など、最初の第1条より前）はドメイン語があれば残す
    kept = [a for a in arts if PAT.search(a)]
    return "\n".join(kept).strip(), len(arts), len(kept)


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(SRC.glob("*.txt")):
        if f.stem in EXCLUDE:
            continue
        text = f.read_text(encoding="utf-8")
        if len(text) < 2000:
            continue
        before = len(text)
        if f.stem in FULL_KEEP:
            out, tier, n_art, n_keep = text, "A:核(丸ごと)", "-", "-"
        else:
            out, n_art, n_keep = filter_by_article(text)
            tier = "B:汎用(条フィルタ)"
        after = len(out)
        (DST / f.name).write_text(out, encoding="utf-8")
        rows.append((f.stem, tier, before, after, n_art, n_keep))

    rows.sort(key=lambda r: -r[3])
    full = sum(r[3] for r in rows if r[1].startswith("A"))
    filt_b = sum(r[2] for r in rows if r[1].startswith("B"))
    filt_a = sum(r[3] for r in rows if r[1].startswith("B"))
    total = full + filt_a

    cols = ["文書", "ティア", "純化前", "純化後", "全条数", "採用条数"]
    with open(CATALOG, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
        fh.write(f"#合計\t-\t{full+filt_b:,}\t{total:,}\t-\t-\n")

    print(f"{'純化前':>10} {'純化後':>10}  残%  ティア  文書")
    print("-" * 74)
    for stem, tier, b, a, na, nk in rows:
        pct = f"{a/b*100:3.0f}%" if b else "  -"
        extra = f"[{nk}/{na}条]" if tier.startswith("B") else ""
        print(f"{b:>10,} {a:>10,}  {pct}  {tier:16} {stem} {extra}")
    print("-" * 74)
    print(f"Tier A 核(丸ごと)   : {full:,}字")
    print(f"Tier B 汎用(条抽出) : {filt_b:,} → {filt_a:,}字 (残{filt_a/filt_b*100:.0f}%)")
    print(f"\n=== ドメイン純化コレクション: {total:,}字 ===")
    print(f"    (丸ごと {full+filt_b:,}字 から 汎用ノイズ {filt_b-filt_a:,}字を除去)")
    print(f"出力: {DST}")


if __name__ == "__main__":
    main()
