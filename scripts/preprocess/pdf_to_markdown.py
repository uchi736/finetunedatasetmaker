# -*- coding: utf-8 -*-
"""PDF を見出し付きの Markdown にする (2026-11-13)。

変換は Graph Builder の PDF 変換器 (backend/src/document_sources/pdf_regions) をそのまま使う。
  本文の文字は PDF の文字層 (pypdfium2)、ページの構造 (領域・読み順・表) は Nemotron Parse、
  見出しの段は番号の規則 (1. / 2.1 など)。図は図中の文字と題だけ残す (VLM は呼ばない)。
これまでの技報のテキストは Azure Document Intelligence の出力で、見出しの印が無く、
見出しと本文がつながっていた (「1.緒言現在,火力発電用…」)。機体の外にも出ていた。

Graph Builder の backend のイメージで動かす (変換器と依存をそのまま使うため。Nemotron Parse :8022 が要る):
  (リポジトリの直下で実行する。AI_STACK はリポジトリの 2 つ上の置き場で、コンテナにも同じパスで見せる: AI_STACK=$(cd ../.. && pwd))
  docker run --rm --memory=4g --cpus=2 --network host --entrypoint python \
    -v "$AI_STACK:$AI_STACK" -w "$PWD" \
    llm-graph-builder-backend:latest scripts/preprocess/pdf_to_markdown.py \
    --pdf-dir data/output/boiler_pdfs --out-dir data/output/domain_cpt_corpus/markdown/gihou [--limit 3]

出力: <out-dir>/<PDF の名前>.md と、_stats.tsv (ページ数・字数・秒)。済みの PDF は飛ばす。
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

# 既定はリポジトリの 2 つ上 (AI_STACK) にある Graph Builder の backend
GB_BACKEND = os.getenv("GB_BACKEND", str(Path(__file__).resolve().parents[4] / "llm-graph-builder" / "backend"))

_CJK = "一-龥ぁ-んァ-ヶー々"
_SPACED = re.compile(rf"(?<=[{_CJK}]) (?=[{_CJK}])")
_NUM_HEAD = re.compile(r"^(\d{1,2})\.\s?(\d{1,2})(?:\.\s?(\d{1,2}))?\s+(\S.{0,38})$")


def normalize_headings(md: str) -> str:
    """学術誌の PDF に多い書式を、見出し分割が拾える形にそろえる。

    - 見出しの字間の空白を詰める (「## 1. 緒 言」→「## 1. 緒言」)
    - 「2. 1 供 試 材」のように番号の途中に空白がある短い行を見出しにする (「### 2.1 供試材」)
    - 「図中の文字: …」の行を落とす (図の中の数字や記号の羅列で、学習文として意味が無い)
    """
    out = []
    for line in md.split("\n"):
        s = line.strip()
        if s.startswith("図中の文字:"):
            continue
        if s.startswith("#"):
            out.append(_SPACED.sub("", line))
            continue
        m = _NUM_HEAD.match(s)
        if m and not s.endswith(("。", "．", ".", "，", ",")) and not re.search(r"\d\s*(mm|MPa|K|h|%)\b", s):
            number = ".".join(x for x in m.groups()[:3] if x)
            out.append("#" * (2 + number.count(".")) + f" {number} " + _SPACED.sub("", m.group(4)))
            continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="名前にこの文字列を含む PDF だけ")
    ap.add_argument("--parse-url", default="http://localhost:8022/v1")
    ap.add_argument("--concurrency", type=int, default=2, help="Nemotron Parse への同時の要求数")
    args = ap.parse_args()

    sys.path.insert(0, GB_BACKEND)
    from src.document_sources.pdf_regions import RegionsConfig, convert_pdf

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(p for p in Path(args.pdf_dir).glob("*.pdf") if args.only in p.name)
    if args.limit:
        pdfs = pdfs[: args.limit]
    # 図の扱いは変換器の側で「図中の文字と題だけを残す」に固定された (2026-11-14 に設定項目 figures が無くなった)
    cfg = RegionsConfig(parse_url=args.parse_url, parse_concurrency=args.concurrency,
                        title_line=False, lock_dir="")
    stats = open(out_dir / "_stats.tsv", "a", encoding="utf-8")
    done = fail = 0
    for pdf in pdfs:
        out = out_dir / f"{pdf.stem}.md"
        if out.exists() and out.stat().st_size > 0:
            continue
        t0 = time.time()
        res = convert_pdf(str(pdf), cfg)
        if res is None or not res.pages:
            fail += 1
            print(f"[失敗] {pdf.name}", flush=True)
            stats.write(f"{pdf.stem}\t0\t0\t{time.time()-t0:.1f}\tFAIL\n")
            stats.flush()
            continue
        md = normalize_headings("\n\n".join(text for _, text in res.pages)).strip() + "\n"
        out.write_text(md, encoding="utf-8")
        done += 1
        sec = time.time() - t0
        print(f"[済] {pdf.stem[:40]:40} {len(res.pages):3} ページ {len(md):6} 字 {sec:5.1f} 秒", flush=True)
        stats.write(f"{pdf.stem}\t{len(res.pages)}\t{len(md)}\t{sec:.1f}\tOK\n")
        stats.flush()
    print(f"変換 {done} / 失敗 {fail} / 対象 {len(pdfs)}")


if __name__ == "__main__":
    main()
