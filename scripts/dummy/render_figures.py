#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""図の SVG を、ブラウザで描画して PNG の画像にする (2026-11-22)。playwright の入ったコンテナで動かす。

  docker run --rm --memory=4g --cpus=2 --network none -v <リポジトリ>:<リポジトリ> -w <リポジトリ> shots-playwright:1.49 \\
    python scripts/dummy/render_figures.py data/dummy_main/figs
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

d = Path(sys.argv[1]); n = 0; issues = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 800, "height": 520}, device_scale_factor=2)
    for svg in sorted(d.glob("*.svg")):
        png = svg.with_suffix(".png")
        if png.exists() and png.stat().st_mtime >= svg.stat().st_mtime:
            continue
        pg.set_content('<html><body style="margin:0;background:#fff">' + svg.read_text(encoding="utf-8").replace("<svg ", '<svg width="800" height="520" ', 1) + "</body></html>")
        pg.locator("svg").first.screenshot(path=str(png)); n += 1
        # 文字の重なりと、枠からのはみ出しを調べる (描き直しの材料にする)
        issues[svg.stem] = pg.evaluate("""() => {
            const ts = [...document.querySelectorAll('svg text')].map(e => ({s: e.textContent.trim(), r: e.getBoundingClientRect()})).filter(x => x.s);
            const out = [];
            for (const x of ts) if (x.r.left < 2 || x.r.top < 2 || x.r.right > 798 || x.r.bottom > 518) out.push('文字「' + x.s + '」が図の枠からはみ出している');
            for (let i = 0; i < ts.length; i++) for (let j = i + 1; j < ts.length; j++) {
                const a = ts[i].r, b = ts[j].r;
                const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
                if (w > 3 && h > 3 && w * h > 0.12 * Math.min(a.width * a.height, b.width * b.height)) out.push('文字「' + ts[i].s + '」と「' + ts[j].s + '」が重なっている');
            }
            return out;
        }""")
    b.close()
old = json.load(open(d.parent / "figs_layout.json", encoding="utf-8")) if (d.parent / "figs_layout.json").exists() else {}
old.update(issues)
json.dump(old, open(d.parent / "figs_layout.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
bad = {k: v for k, v in old.items() if v}
print(f"画像にした図 {n} 枚 ({d})。文字の重なり・はみ出しのある図 {len(bad)} 枚 / {len(old)} 枚")
