# -*- coding: utf-8 -*-
"""文字起こし (OCR) した Markdown を、分割の前に整える (2026-11-14)。

doc-parser (MinerU) の出力には、学習文に要らないものが混じる:
  - 図の画像へのリンク (![](http://.../images/xxx.jpg))
  - HTML の表 (<table><tr><td>…)。スキャンの材料表では中身が空のセルだけの表も出る
ここでは次だけを行う (本文の字は直さない):
  - 画像へのリンクを落とす
  - HTML の表を「| セル | セル |」の行に直す。中身のある行だけ残し、全部が空の表は落とす
  - 連続した空行を詰める

使い方:
  python3 scripts/preprocess/clean_ocr_markdown.py --src <OCR の .md の置き場> --out <出力先>
出力: <出力先>/<同じ名前>.md と、標準出力に文書ごとの数 (字数・表・落とした表・画像・JIS 外の字の割合)。
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)
ROW = re.compile(r"<tr\b.*?</tr>", re.S | re.I)
CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.S | re.I)
# HTML の印だけに一致させる (本文の不等号「<」から次の「>」までを呑まないように、印の名前を限り、行をまたがせない)
TAG = re.compile(r"</?(?:table|thead|tbody|tr|td|th|br|p|div|span|sup|sub|b|i|u|strong|em|html|body)\b[^<>\n]*>", re.I)


def table_to_rows(m: re.Match, stat: dict) -> str:
    rows = []
    for r in ROW.findall(m.group(0)):
        cells = [re.sub(r"\s+", " ", html.unescape(TAG.sub("", c))).strip() for c in CELL.findall(r)]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    stat["表"] += 1
    if not rows:
        stat["落とした表"] += 1
        return ""
    return "\n" + "\n".join(rows) + "\n"


def non_jis_ratio(text: str) -> float:
    """JIS (cp932) に無い字の割合。簡体字や記号の化けなど、読み誤りの目安。"""
    chars = [c for c in text if not c.isspace()]
    bad = 0
    for c in chars:
        try:
            c.encode("cp932")
        except UnicodeEncodeError:
            bad += 1
    return bad / max(1, len(chars))


# 経済産業省の掲載 PDF のうち、高圧ガス保安協会の刊行物 (例示基準集) を写したものの表紙の行。
# 通達本文は著作権法 13 条で自由だが、表紙は協会のものなので落とす (冒頭 15 行の中で行全体が一致するものだけ)
COVER_LINES = {"特定設備検査規則関係例示基準集", "一般高圧ガス保安規則関係例示基準集", "改訂版", "高圧ガス保安協会"}


def drop_cover(md: str, stat: dict) -> str:
    lines = md.split("\n")
    head, rest = lines[:15], lines[15:]
    kept = [l for l in head if l.strip().lstrip("# ").replace("検查", "検査") not in COVER_LINES]
    stat["表紙の行"] = len(head) - len(kept)
    return "\n".join(kept + rest)


def clean(md: str) -> tuple[str, dict]:
    stat = {"表": 0, "落とした表": 0, "画像": len(IMG.findall(md))}
    md = drop_cover(md, stat)
    md = IMG.sub("", md)
    md = TABLE.sub(lambda m: table_to_rows(m, stat), md)
    md = TAG.sub("", md)                       # 表の外に残った HTML の印
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    stat["字"] = len(md)
    stat["JIS 外の字"] = f"{non_jis_ratio(md) * 100:.2f}%"
    return md, stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.src).glob("*.md")):
        raw = f.read_text(encoding="utf-8")
        md, stat = clean(raw)
        (out / f.name).write_text(md, encoding="utf-8")
        print(f"{f.stem[:40]:40} もと {len(raw):>7} 字 → {stat}")


if __name__ == "__main__":
    main()
