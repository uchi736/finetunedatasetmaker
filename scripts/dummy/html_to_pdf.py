# -*- coding: utf-8 -*-
"""ダミー文書の HTML を PDF にする (2026-11-22)。前処理 (PDF → Markdown → チャンク) の入力を、実物の社内規定と同じ形にそろえる。

playwright の入ったコンテナで動かす (GPU 不要、外部通信なし):
  (リポジトリの直下で実行する。AI_STACK はリポジトリの 2 つ上の置き場で、コンテナにも同じパスで見せる: AI_STACK=$(cd ../.. && pwd))
  docker run --rm --memory=3g --cpus=2 --network none -v "$AI_STACK:$AI_STACK" \\
    -w "$PWD" shots-playwright:1.49 \\
    python3 scripts/dummy/html_to_pdf.py --html-dir data/dummy_main_v3/html --out-dir data/dummy_main_v3/pdf [--limit 5]
済みの PDF は飛ばす。A4、余白 18mm。画面用の灰色の背景と影は外す。
"""
import argparse, time
from pathlib import Path
from playwright.sync_api import sync_playwright

PRINT_CSS = ("body{background:#fff !important} .sheet{box-shadow:none !important;margin:0 auto !important;padding:0 !important;max-width:none !important} "
             "img,svg{max-width:100% !important;height:auto !important} figure,.fig{max-width:100% !important;overflow:visible !important}")

ap = argparse.ArgumentParser()
ap.add_argument("--html-dir", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="")
a = ap.parse_args()
src = sorted(p for p in Path(a.html_dir).glob("*.html") if a.only in p.name)
src = src[:a.limit] if a.limit else src
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
done = skip = 0; t0 = time.time()
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page()
    for f in src:
        dst = out / (f.stem + ".pdf")
        if dst.exists() and dst.stat().st_size > 1000:
            skip += 1; continue
        page.goto(f.resolve().as_uri(), wait_until="load")
        page.add_style_tag(content=PRINT_CSS)
        page.pdf(path=str(dst), format="A4", print_background=True,
                 margin={"top": "18mm", "bottom": "18mm", "left": "18mm", "right": "18mm"})
        done += 1
    b.close()
print(f"PDF にした {done} 本 / 済みで飛ばした {skip} 本 / {time.time() - t0:.0f} 秒 → {out}")
