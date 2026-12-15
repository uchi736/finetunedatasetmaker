# -*- coding: utf-8 -*-
"""法令のテキストを、章・節・条を見出しにした Markdown に直す (2026-11-13)。

目的: 学習用コーパスのチャンクを条の単位で切り、各チャンクに法令名と条の見出しを付けるための前段。
  これまでの分割 (chunk_sentences.py) は字数で詰めるだけで条の境目を見ず、法令名も落ちていた。
  その結果、条や表の途中から始まるチャンクが法令 900 チャンク中 867 あり、
  主文が前のチャンクに残って書き換えで意味が反転する誤りが出ていた。

ここでは Markdown にするところまで。分割は Graph Builder の見出しパンくず付き分割を使う (chunk_markdown.py)。

見出しの段:
  ##     編・章、附則、別表・様式 (題の行だけ。別表を引く文や表の欄は見出しにしない)
  ###    節
  ####   款・目
  #####  条 (直前の「(見出し)」を「第六十二条(安全弁)」のように付ける)

原文の書式は 3 通りある。どれも同じ規則で扱う:
  - 「第六十二条　本文」と 1 行に続く書式 (構造規格 3 本)
  - 「第十九条」だけで 1 行、号の印 (一、イ、２) も 1 行ずつの書式 (e-Gov 由来)
  - PDF 由来で文の途中で行が折り返されている書式 (解釈 2 本)。折り返しはつなぐ

落とすもの: 目次の行 (「第一節　安全弁…(第六十二条―第六十五条)」)、改正の注記 (「(令元厚労告四八・一部改正)」)、
            添付画像の案内。学習文として意味が無く、条番号の誤った結び付きの元になるため。

使い方:
  python scripts/preprocess/regulation_markdown.py                      # regulations/*.txt → markdown/regulation/*.md
  python scripts/preprocess/regulation_markdown.py --doc 03_boiler_kouzou --show 60
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "output" / "domain_cpt_corpus" / "regulations"
OUT = ROOT / "data" / "output" / "domain_cpt_corpus" / "markdown" / "regulation"

NUM = r"[〇一二三四五六七八九十百千0-9]+"
ARTICLE = re.compile(rf"^第\s*{NUM}\s*条(?:の{NUM})*(?=$|[ 　])")
CHAPTER = re.compile(rf"^第{NUM}([編章節款目])(?:の{NUM})?(?=$|[ 　])")
TOC_TAIL = re.compile(r"[（(]第.{1,30}条.{0,30}[）)]\s*$")
CAPTION = re.compile(r"^[（(][^（()）]{1,40}[）)]$")
REVISION = re.compile(r"^[（(][^（()）]*(?:改正|追加|繰下|繰上|全改|旧[^）)]*条)[^（()）]*[）)]$")
SUPPLEMENT = re.compile(r"^附\s*則")
APPENDIX = re.compile(rf"^(?:別表|様式|別記|別図)(?:第{NUM}号?)?(?:の{NUM})?(?:\s*[（(][^（()）]*[）)])*")
# 1 行に印だけがある号・項 (次の行の本文とつなぐ)
MARKER = re.compile(
    r"^(?:[一二三四五六七八九十百]+|[0-9]{1,3}|[イロハニホヘトチリヌルヲワカヨタレソツネナラムウヰノオクヤマケフコエテアサキユメミシヱヒモセス]"
    r"|[（(][0-9一二三四五六七八九十イロハニホヘトチリヌ]{1,3}[）)])$")
NOISE = ("添付一覧", "添付画像はありません", "該当ページ数", "ページ移動")
LEVEL = {"編": 2, "章": 2, "節": 3, "款": 4, "目": 4}
SENTENCE_END = "。）)」:："


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def is_appendix_title(n: str) -> bool:
    """別表・様式の題の行かどうか。「別表第七に掲げる建設機械」のように別表を引く文や表の欄は題にしない。

    題は「別表第三(第四十一条関係)」「別表第4 液化ガス設備に属する管の長手継手の効率 (第67条関係)」の形で、
    番号 (と括弧書き) の直後に助詞や「第一号」が続かない。
    """
    m = APPENDIX.match(n)
    if not m or "。" in n:
        return False
    rest = n[m.end():].lstrip()
    return not re.match(r"[ぁ-ん第、]", rest)


def is_wrapped(lines: list[str]) -> bool:
    """PDF 由来で文の途中で折り返されている文書かどうか (行が短く、句点で終わらない行が多い)。"""
    body = [l for l in lines if len(l) > 15]
    if len(body) < 50:
        return False
    open_end = sum(1 for l in body if l.rstrip()[-1:] not in SENTENCE_END) / len(body)
    # e-Gov 由来の文書も号の印で行が短いが、長い条文は 1 行に数百字ある。折り返された文書は最長の行も短い
    return max(len(l) for l in body) < 200 and statistics.median(len(l) for l in body) < 60 and open_end > 0.5


def starts_block(line: str) -> bool:
    """見出し・条・号など、新しいまとまりの先頭になる行かどうか。"""
    n = nfkc(line)
    return bool(ARTICLE.match(n) or CHAPTER.match(n) or SUPPLEMENT.match(n) or is_appendix_title(n)
                or CAPTION.match(n) or re.match(r"^(?:[一二三四五六七八九十]+|[0-9]{1,3}|[イロハニホヘト]|[（(][^）)]{1,3}[）)])[ 　]", n))


def unwrap(lines: list[str]) -> list[str]:
    """折り返しをつなぐ。句点などで終わる行、次が新しいまとまりの行では切る。"""
    out, buf = [], ""
    for line in lines:
        s = line.strip()
        if not s:
            if buf:
                out.append(buf)
                buf = ""
            continue
        if buf and (starts_block(s) or buf[-1] in SENTENCE_END):
            out.append(buf)
            buf = s
        else:
            buf = buf + s if buf else s
    if buf:
        out.append(buf)
    return out


def convert(text: str) -> tuple[str, dict]:
    raw = [l.rstrip() for l in text.split("\n")]
    stat = {"条": 0, "章節": 0, "目次の行": 0, "改正の注記": 0, "つないだ号の印": 0, "折り返しをつないだ": False}
    lines = [l.strip() for l in raw if l.strip()]
    if is_wrapped(lines):
        lines = unwrap(raw)
        stat["折り返しをつないだ"] = True

    out: list[str] = []
    caption = None        # 条の直前の「(見出し)」
    marker = None         # 1 行だけの号・項の印
    for line in lines:
        n = nfkc(line)
        if any(w in n for w in NOISE):
            continue
        if REVISION.match(n):
            stat["改正の注記"] += 1
            continue
        if n == "目次":
            continue
        ch = CHAPTER.match(n)
        if ch and TOC_TAIL.search(n):
            stat["目次の行"] += 1
            continue
        if CAPTION.match(n) and not MARKER.match(n):
            if caption:                      # 見出しが続いたら前のものは本文として出す
                out.append(caption)
            caption = line
            continue
        art = ARTICLE.match(n)
        if art:
            head = re.sub(r"\s+", "", art.group(0))
            rest = n[art.end():].strip()
            # 「第十条　削除」のような 1 語だけの条もそのまま本文にする
            title = head + (f"（{nfkc(caption)[1:-1]}）" if caption else "")
            out.append("")
            out.append(f"##### {title}")
            if rest:
                out.append(_original_rest(line, rest))
            caption = None
            marker = None
            stat["条"] += 1
            continue
        if caption:                           # 条に付かなかった括弧の行は本文
            out.append(caption)
            caption = None
        if ch:
            out.append("")
            out.append("#" * LEVEL[ch.group(1)] + " " + re.sub(r"[ 　]+", " ", line))
            stat["章節"] += 1
            continue
        if SUPPLEMENT.match(n) and len(n) < 40:
            out.append("")
            out.append("## " + re.sub(r"^附\s*則", "附則", re.sub(r"[ 　]+", " ", line.strip())))
            continue
        if is_appendix_title(n) and len(n) < 60:
            out.append("")
            out.append("## " + line)
            continue
        if MARKER.match(n):
            if marker:
                out.append(marker)
            marker = line
            continue
        if marker:
            out.append(f"{marker}　{line}")
            stat["つないだ号の印"] += 1
            marker = None
        else:
            out.append(line)
    if caption:
        out.append(caption)
    if marker:
        out.append(marker)
    out = drop_toc_headings(out, stat)
    md = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"
    return md, stat


def drop_toc_headings(out: list[str], stat: dict) -> list[str]:
    """最初の条より前にあり、後ろでもう一度出てくる章・節・附則の見出しは目次なので落とす。"""
    first = next((i for i, l in enumerate(out) if l.startswith("##### ")), None)
    if first is None:
        return out
    later = {l for l in out[first:] if re.match(r"^#{2,4} ", l)}
    kept = []
    for i, l in enumerate(out):
        if i < first and re.match(r"^#{2,4} ", l) and l in later:
            stat["目次の行"] += 1
            continue
        kept.append(l)
    return kept


def _original_rest(line: str, rest_nfkc: str) -> str:
    """条番号の後ろの本文を、元の字のまま取り出す (NFKC で長さが変わるので後ろから数える)。"""
    s = line.strip()
    m = re.match(rf"^第\s*[〇一二三四五六七八九十百千0-9０-９]+\s*条(?:の[〇一二三四五六七八九十百千0-9０-９]+)*[ 　]*", s)
    return s[m.end():] if m else rest_nfkc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default="", help="1 文書だけ (拡張子なしの名前)")
    ap.add_argument("--show", type=int, default=0, help="変換結果の先頭 N 行を表示")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.txt"))
    if args.doc:
        files = [f for f in files if f.stem == args.doc]
    total = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        md, st = convert(text)
        (OUT / f"{f.stem}.md").write_text(md, encoding="utf-8")
        src_chars = len(re.sub(r"\s+", "", text))
        md_chars = len(re.sub(r"\s+|#", "", md))
        total += st["条"]
        print(f"{f.stem[:26]:26} 条 {st['条']:4} 章節 {st['章節']:3} 目次 {st['目次の行']:3} 改正注記 {st['改正の注記']:3} "
              f"号の印 {st['つないだ号の印']:5} 折返し {'有' if st['折り返しをつないだ'] else '無'} 字の残り {md_chars / max(src_chars, 1):.3f}")
        if args.show:
            print("\n".join(md.split("\n")[: args.show]))
    print(f"条の見出し 合計 {total}  出力 {OUT}")


if __name__ == "__main__":
    main()
