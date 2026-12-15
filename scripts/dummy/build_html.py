#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本文 (Markdown)・表・図の画像を、文書ごとに 1 つの HTML にまとめる (2026-11-22)。

図は、台帳の図が属する項の中で「図 n」を指す段落のあとに置く (無ければ項の終わり)。画像は HTML の中に埋め込む (1 ファイルで持ち運べる)。
表には、台帳の題から「表 n 題」を付ける。

  python3 scripts/dummy/build_html.py [--root data/dummy_main] [--docs SDB-P108 ...]      → <root>/html/<文書>.html
"""
import argparse
import base64
import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_check import HEAD  # noqa: E402
from ledger import ROOT, Ledger, norm  # noqa: E402

E = html.escape
CSS = """
body{margin:0;background:#e9ecef;color:#111;font-family:"Yu Mincho","Hiragino Mincho ProN","Noto Serif CJK JP",serif;font-size:15px;line-height:1.85}
.sheet{max-width:820px;margin:24px auto;background:#fff;padding:48px 56px 64px;box-shadow:0 1px 6px rgba(0,0,0,.18)}
.co{font-family:"Yu Gothic","Hiragino Sans","Noto Sans CJK JP",sans-serif;font-size:12px;letter-spacing:.2em;color:#333;border-bottom:2px solid #111;padding-bottom:6px;display:flex;justify-content:space-between}
h1{font-family:"Yu Gothic","Hiragino Sans","Noto Sans CJK JP",sans-serif;font-size:22px;margin:22px 0 14px;text-align:center;letter-spacing:.06em}
h2,h3{font-family:"Yu Gothic","Hiragino Sans","Noto Sans CJK JP",sans-serif}
h2{font-size:16.5px;margin:30px 0 8px;border-left:5px solid #111;padding-left:10px}
h3{font-size:15px;margin:20px 0 6px}
p{margin:6px 0;text-indent:1em}
ul{margin:6px 0;padding-left:26px}
table{border-collapse:collapse;margin:8px auto 14px;font-family:"Yu Gothic","Hiragino Sans","Noto Sans CJK JP",sans-serif;font-size:13.5px}
th,td{border:1px solid #333;padding:4px 12px;text-align:left}
th{background:#eceff1}
table.cover{width:100%;margin:0 0 18px} table.cover td:first-child{width:9em;background:#eceff1;font-weight:600}
.tcap,figcaption{font-family:"Yu Gothic","Hiragino Sans","Noto Sans CJK JP",sans-serif;font-size:13.5px;font-weight:600;text-align:center;margin:12px 0 4px}
figure{margin:14px 0 18px;text-align:center} figure img{max-width:100%;border:1px solid #999}
"""


def inline(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", E(s))


def table_html(rows: list[str], cls: str = "") -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.fullmatch(r"\s*\|[\s\-:|]+\|\s*", r)]
    out = [f'<table class="{cls}">' if cls else "<table>"]
    for i, r in enumerate(cells):
        tag = "th" if i == 0 and not cls else "td"
        out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in r) + "</tr>")
    return "\n".join(out + ["</table>"])


def build(L: Ledger, doc: str, md: str, figs: Path) -> str:
    d = L.docs[doc]; w = L.world
    lines = md.replace("\r", "").split("\n")
    fig_of = {}
    for i, fg in enumerate(d.get("figures", []), 1):
        fig_of.setdefault(str(fg["section"]), []).append((i, fg))
    tab_no = {str(t["section"]): (i, t) for i, t in enumerate(d.get("tables", []), 1)}
    out, cur, i, n, placed = [], None, 0, len(lines), set()

    def figure_html(k, fg):
        png = figs / f"{fg['id']}.png"
        if not png.exists():
            return f'<figure><div style="border:1px dashed #999;padding:30px;color:#777">(図の画像が無い: {E(fg["id"])})</div><figcaption>図 {k}　{E(fg["caption"])}</figcaption></figure>'
        b64 = base64.b64encode(png.read_bytes()).decode()
        return f'<figure><img alt="図 {k} {E(fg["caption"])}" src="data:image/png;base64,{b64}"><figcaption>図 {k}　{E(fg["caption"])}</figcaption></figure>'

    def flush_figs():
        for k, fg in fig_of.get(cur, []):
            if k not in placed:
                out.append(figure_html(k, fg)); placed.add(k)

    while i < n:
        ln = lines[i]
        if ln.startswith("# "):
            out.append(f'<div class="co"><span>{E(w["company"]["name"])}　{E(w["company"]["division"])}</span><span>設計規定　{E(doc)}</span></div><h1>{inline(ln[2:].strip())}</h1>'); i += 1; continue
        m = HEAD.match(ln)
        if m or re.match(r"^#{2,4}\s", ln):
            flush_figs()
            level = len(ln) - len(ln.lstrip("#"))
            cur = m.group(2) if m else None
            out.append(f"<h{min(level, 3)}>{inline(ln.lstrip('#').strip())}</h{min(level, 3)}>"); i += 1; continue
        if ln.lstrip().startswith("|"):
            j = i
            while j < n and lines[j].lstrip().startswith("|"):
                j += 1
            if cur is None:
                out.append(table_html(lines[i:j], "cover"))
            else:
                if cur in tab_no:
                    out.append(f'<div class="tcap">表 {tab_no[cur][0]}　{E(tab_no[cur][1]["caption"])}</div>')
                out.append(table_html(lines[i:j]))
            i = j; continue
        if re.match(r"^\s*[-・]\s", ln):
            j = i; items = []
            while j < n and re.match(r"^\s*[-・]\s", lines[j]):
                items.append(re.sub(r"^\s*[-・]\s", "", lines[j])); j += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>"); i = j; continue
        if ln.strip():
            out.append(f"<p>{inline(ln.strip())}</p>")
            for k, fg in fig_of.get(cur, []):
                if k not in placed and re.search(rf"図{k}(?!\d)", norm(ln)):
                    out.append(figure_html(k, fg)); placed.add(k)
        i += 1
    flush_figs()
    return ('<!DOCTYPE html>\n<html lang="ja">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{E(doc)} {E(d['title'])}</title>\n<style>{CSS}</style>\n</head>\n<body>\n<div class=\"sheet\">\n" + "\n".join(out) + "\n</div>\n</body>\n</html>\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
    ap.add_argument("--docs", nargs="*")
    a = ap.parse_args()
    root = Path(a.root); L = Ledger(root); out = root / "html"; out.mkdir(exist_ok=True)
    n = size = miss = 0
    for p in sorted((root / "docs").glob("SDB-*.md")):
        if a.docs and p.stem not in a.docs or p.stem not in L.docs:
            continue
        h = build(L, p.stem, p.read_text(encoding="utf-8"), root / "figs")
        miss += h.count("図の画像が無い")
        (out / f"{p.stem}.html").write_text(h, encoding="utf-8"); n += 1; size += len(h)
    print(f"HTML {n} 本 ({out})、合計 {size / 1e6:.1f} MB、画像の無い図 {miss} 枚")


if __name__ == "__main__":
    main()
