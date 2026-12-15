# -*- coding: utf-8 -*-
"""ボイラ関連技報138本を Azure Document Intelligence で高品質再抽出する。

素の get_text() は多段組・表・図・縦書きを壊れたテキストにするため、Azure DI の
レイアウト解析（正しい読み順）で抽出し、後処理で表をセル平文化・図を除去する。
図表のLLMテキスト化(vision/convert_tables)は使わない（GPUホストへの大量呼び出し＝
暴走リスク回避のため）。

入力 : data/output/boiler_pdfs/*.pdf
出力 : data/output/domain_cpt_corpus/gihou_azuredi/{stem}.txt
        data/output/domain_cpt_corpus/gihou_azuredi/_progress.tsv

特徴:
  - 再開可能（出力txtが既にあればスキップ）
  - 1本が失敗しても継続（エラーはログに記録）

使い方: python scripts/extract/extract_gihou_azuredi.py
"""
from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "scripts"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

logging.disable(logging.INFO)  # Azure SDKの冗長ログを抑制

from extract.datasetmaker import AdvancedPDFProcessor  # noqa: E402

PDF_DIR = ROOT / "data" / "output" / "boiler_pdfs"
OUT_DIR = ROOT / "data" / "output" / "domain_cpt_corpus" / "gihou_azuredi"
PROGRESS = OUT_DIR / "_progress.tsv"


def flatten_tables(s: str) -> str:
    """<table> を セルテキストの空白連結に平坦化（HTMLタグ除去）。"""
    def repl(m):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", m.group(0), flags=re.S)
        tds = [re.sub(r"<[^>]+>", "", c).strip() for c in tds]
        tds = [c for c in tds if c]
        return (" ".join(tds) + "\n") if tds else ""
    return re.sub(r"<table>.*?</table>", repl, s, flags=re.S)


def clean_markdown(s: str) -> str:
    """Azure DI のMarkdown出力をCPT用プレーンテキストに整形。"""
    s = re.sub(r"<figure>.*?</figure>", "", s, flags=re.S)   # 図プレースホルダ除去
    s = flatten_tables(s)                                     # 表→セル平文
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"^#+\s*", "", s, flags=re.M)                  # 見出し記号除去（本文は残す）
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    print(f"対象 {len(pdfs)} 本 / 出力 {OUT_DIR}")

    proc = AdvancedPDFProcessor(
        chunk_size=100000, chunk_overlap=0, use_azure_di=True,
        clean_level="aggressive", extract_tables=True, extract_images=False,
    )

    done = ok = skip = err = 0
    t_start = time.time()
    with open(PROGRESS, "a", encoding="utf-8") as plog:
        for i, p in enumerate(pdfs, 1):
            out = OUT_DIR / (p.stem + ".txt")
            if out.exists() and out.stat().st_size > 0:
                skip += 1
                continue
            t0 = time.time()
            try:
                chunks = proc.process_pdf(str(p))
                raw = "\n".join(c.text for c in chunks)
                text = clean_markdown(raw)
                out.write_text(text, encoding="utf-8")
                dt = time.time() - t0
                ok += 1
                line = f"OK\t{p.stem}\t{len(text)}\t{dt:.1f}s"
            except Exception as e:  # noqa
                err += 1
                line = f"ERR\t{p.stem}\t0\t{type(e).__name__}: {e}"
            done += 1
            plog.write(line + "\n"); plog.flush()
            elapsed = time.time() - t_start
            eta = elapsed / max(done, 1) * (len(pdfs) - skip - done)
            print(f"[{i}/{len(pdfs)}] {line[:70]}  (経過{elapsed/60:.1f}分 / 残り推定{eta/60:.0f}分)")
            sys.stdout.flush()

    print(f"\n=== 完了 ===  成功{ok} / スキップ{skip} / 失敗{err} / 計{len(pdfs)}")
    total = sum(len(f.read_text(encoding='utf-8')) for f in OUT_DIR.glob('*.txt'))
    print(f"抽出テキスト合計: {total:,}字")


if __name__ == "__main__":
    main()
