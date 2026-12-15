# -*- coding: utf-8 -*-
"""文字層の無い PDF (スキャンした通達など) を、稼働中の doc-parser (MinerU、:8770) で Markdown にする (2026-11-13)。

pdf_to_markdown.py は文字層から本文を取るので、画像だけの PDF は読めない。こちらは文字起こし (OCR) の経路。
長い PDF は数ページずつに分けて順に送り、分けた単位で控えを残す (途中で止めても続きから進む)。
要求は 1 本ずつ送る (doc-parser は GPU を使うので並べない)。

使い方:
  python3 scripts/preprocess/ocr_pdf_to_markdown.py --pdf <PDF> --out <出力 .md> [--part-pages 8] [--title 文書名]

要るもの: poppler (pdfinfo / pdfseparate / pdfunite)、doc-parser が :8770 で動いていること。
出力の文字は OCR 由来なので、数字や記号の読み誤りを含む。学習に使う側で出典に OCR の印を付けること。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

URL = "http://127.0.0.1:8770/mineru/parse"

# OCR が旧字・異体字で返しやすい字を、法令の表記にそろえる (意味は変えない)
_FIX = str.maketrans({"查": "査", "压": "圧", "气": "気", "强": "強", "净": "浄"})


def pages_of(pdf: Path) -> int:
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"^Pages:\s+(\d+)", out, re.M).group(1))


def post(pdf: Path, timeout: int) -> str:
    boundary = uuid.uuid4().hex
    kind = "image/png" if pdf.suffix == ".png" else "application/pdf"
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"lang\"\r\n\r\njapan\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"part{pdf.suffix}\"\r\n"
        f"Content-Type: {kind}\r\n\r\n".encode(),
        pdf.read_bytes(),
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
    # 応答は Markdown の本文そのもの。JSON で返る版にも備える
    if raw.lstrip().startswith("{"):
        try:
            d = json.loads(raw)
            raw = d.get("markdown") or d.get("md") or d.get("content") or raw
        except ValueError:
            pass
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part-pages", type=int, default=8)
    ap.add_argument("--title", default="")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--as-image", action="store_true", help="ページを画像にして 1 枚ずつ送る (結合を禁じる設定の PDF 用)")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()

    pdf, out = Path(a.pdf), Path(a.out)
    work = out.parent / "_ocr_parts" / out.stem
    work.mkdir(parents=True, exist_ok=True)
    n = pages_of(pdf)
    t0 = time.time()
    texts = []
    for first in range(1, n + 1, a.part_pages):
        last = min(first + a.part_pages - 1, n)
        cache = work / f"p{first:04d}-{last:04d}.md"
        if cache.exists() and cache.stat().st_size > 0:
            texts.append(cache.read_text(encoding="utf-8"))
            continue
        t = time.time()
        if a.as_image:
            # ページを画像にして 1 枚ずつ送る (結合を禁じる設定の PDF は pdfunite で分けられないため)
            sends = []
            for i in range(first, last + 1):
                stem = work / f"img-{i:04d}"
                subprocess.run(["pdftoppm", "-r", str(a.dpi), "-png", "-singlefile", "-f", str(i), "-l", str(i),
                                str(pdf), str(stem)], check=True)
                sends.append(stem.with_suffix(".png"))
        else:
            part = work / f"p{first:04d}-{last:04d}.pdf"
            subprocess.run(["pdfseparate", "-f", str(first), "-l", str(last), str(pdf), str(work / "pg-%04d.pdf")], check=True)
            singles = [str(work / f"pg-{i:04d}.pdf") for i in range(first, last + 1)]
            if len(singles) == 1:
                Path(singles[0]).rename(part)
            else:
                subprocess.run(["pdfunite", *singles, str(part)], check=True)
                for s in singles:
                    Path(s).unlink()
            sends = [part]
        mds = []
        for one in sends:
            got = ""
            for attempt in (1, 2):
                try:
                    got = post(one, a.timeout)
                    break
                except Exception as e:  # noqa: BLE001  落ちた部は 1 回だけやり直す
                    print(f"  [失敗 {attempt}/2] {one.name}: {type(e).__name__} {e}", flush=True)
                    time.sleep(20)
            mds.append(got.strip())
            one.unlink(missing_ok=True)
        md = "\n\n".join(x for x in mds if x).translate(_FIX)
        if md.strip() and all(mds):
            cache.write_text(md, encoding="utf-8")
        texts.append(md)
        print(f"  p{first}-{last}/{n}  {len(md)} 字  {time.time() - t:.0f} 秒", flush=True)

    body = "\n\n".join(x.strip() for x in texts if x.strip())
    body = re.sub(r"\n{3,}", "\n\n", body)
    if a.title and not body.lstrip().startswith("# "):
        body = f"# {a.title}\n\n" + body
    out.write_text(body + "\n", encoding="utf-8")
    print(f"[済] {out.name}  {n} ページ  {len(body)} 字  {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    sys.exit(main())
