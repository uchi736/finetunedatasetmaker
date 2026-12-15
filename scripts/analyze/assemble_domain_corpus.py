# -*- coding: utf-8 -*-
"""ドメイン特化CPTの推奨セットを1か所に集約する。

構成 = 純化法令（条フィルタ済）＋ ボイラ関連技報138件（全文抽出）
  - 法令: data/input/boiler_regulations/text_domain/*.txt をコピー
  - 技報: data/output/boiler_pdfs/*.pdf を全文抽出してテキスト化

出力: data/output/domain_cpt_corpus/
  - regulations/*.txt   純化法令
  - gihou/*.txt         技報(全文抽出)
  - corpus.jsonl        {"text","source","doc"} 形式（pipeline投入用）
  - manifest.tsv        文書別の文字数・出典

使い方: python scripts/analyze/assemble_domain_corpus.py
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import fitz  # PyMuPDF

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
REG_SRC = ROOT / "data" / "input" / "boiler_regulations" / "text_domain"
PDF_SRC = ROOT / "data" / "output" / "boiler_pdfs"
OUT = ROOT / "data" / "output" / "domain_cpt_corpus"
REG_OUT = OUT / "regulations"
GIHOU_OUT = OUT / "gihou"


def main() -> None:
    for d in (REG_OUT, GIHOU_OUT):
        d.mkdir(parents=True, exist_ok=True)

    records = []      # corpus.jsonl 用
    manifest = []     # (doc, source, chars)

    # --- 1) 純化法令をコピー ---
    reg_chars = 0
    for f in sorted(REG_SRC.glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        shutil.copy2(f, REG_OUT / f.name)
        reg_chars += len(text)
        records.append({"text": text, "source": "regulation", "doc": f.stem})
        manifest.append((f.stem, "法令(純化)", len(text)))

    # --- 2) ボイラ技報138件を全文抽出 ---
    gihou_chars = 0
    empty = []
    for p in sorted(PDF_SRC.glob("*.pdf")):
        doc = fitz.open(p)
        try:
            text = "".join(doc[i].get_text() for i in range(doc.page_count))
        finally:
            doc.close()
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        out = GIHOU_OUT / (p.stem + ".txt")
        out.write_text(text, encoding="utf-8")
        gihou_chars += len(text)
        if len(text) < 200:
            empty.append(p.name)
        records.append({"text": text, "source": "gihou", "doc": p.stem})
        manifest.append((p.stem, "技報(全文)", len(text)))

    # --- 3) corpus.jsonl ---
    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- 4) manifest.tsv ---
    with open(OUT / "manifest.tsv", "w", encoding="utf-8") as fh:
        fh.write("doc\tsource\tchars\n")
        for doc, src, c in manifest:
            fh.write(f"{doc}\t{src}\t{c}\n")

    total = reg_chars + gihou_chars
    print("=== ドメイン特化CPT 推奨セット 集約完了 ===")
    print(f"法令(純化)      : {len([m for m in manifest if m[1].startswith('法令')]):>4}文書 / {reg_chars:>10,}字")
    print(f"技報(ボイラ138) : {len([m for m in manifest if m[1].startswith('技報')]):>4}本   / {gihou_chars:>10,}字")
    print(f"合計            : {len(records):>4}件   / {total:>10,}字 (≒{total/10000:.0f}万字)")
    if empty:
        print(f"\n本文ほぼ無し(画像PDF等) {len(empty)}件: {', '.join(empty[:8])}{'...' if len(empty)>8 else ''}")
    print(f"\ncorpus.jsonl  : {OUT/'corpus.jsonl'}  ({len(records)}レコード)")
    print(f"出力ルート    : {OUT}")


if __name__ == "__main__":
    main()
