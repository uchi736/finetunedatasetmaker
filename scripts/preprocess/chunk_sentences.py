# -*- coding: utf-8 -*-
"""文境界を守るチャンク分割（CPT向け）。

固定長分割は長い条文・文を途中で分断するため、CPTの学習信号が劣化する。
本スクリプトは「文末(。)と構造改行」で文に分割し、文を跨がずに目標長まで
貪欲に結合する。目標長を超える単文は切らずに丸ごと1チャンクにする。
オーバーラップは付けない（CPTで重複テキストは過学習要因になるため）。

入力 : {"text",...} JSONL（文書単位 or 任意）
出力 : {"text","source","doc"} JSONL（文境界チャンク）

使い方:
  python scripts/preprocess/chunk_sentences.py in.jsonl -o out.jsonl --target 1300 --hard 1700
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 文末（。！？）の直後で分割。閉じ括弧・引用符はまとめて文末側に残す。
_SENT_END = re.compile(r"(?<=[。！？])(?![」』）)】])")


def split_sentences(text: str) -> list[str]:
    """テキストを文単位に分割。構造改行も文境界として扱う。"""
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # 行内を文末で分割（長い条文も文単位になる）
        for s in _SENT_END.split(line):
            s = s.strip()
            if s:
                units.append(s)
    return units


def chunk_sentences(sentences: list[str], target: int, hard: int) -> list[str]:
    """文を跨がずに target 文字まで貪欲結合。hard 超の単文は単独チャンク。"""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        if len(s) > hard:
            if cur:
                chunks.append("\n".join(cur))
                cur, cur_len = [], 0
            chunks.append(s)  # 長い単文は切らずに丸ごと
            continue
        add = len(s) + (1 if cur else 0)
        if cur and cur_len + add > target:
            chunks.append("\n".join(cur))
            cur, cur_len = [s], len(s)
        else:
            cur.append(s)
            cur_len += add
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def process(input_file: str, output_file: str, target: int = 1300, hard: int = 1700,
            min_chars: int = 30) -> dict:
    src, dst = Path(input_file), Path(output_file)
    n_doc = n_chunk = 0
    ends_clean = 0
    by_src: dict[str, int] = {}
    with open(dst, "w", encoding="utf-8") as fo:
        for line in open(src, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            t = (d.get("text") or "").strip()
            if not t:
                continue
            n_doc += 1
            sents = split_sentences(t)
            for ch in chunk_sentences(sents, target, hard):
                ch = ch.strip()
                if len(ch) < min_chars:
                    continue
                rec = {"text": ch, "source": d.get("source", ""), "doc": d.get("doc", "")}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_chunk += 1
                if ch.rstrip().endswith(("。", "！", "？", "）", "」")):
                    ends_clean += 1
                by_src[rec["source"]] = by_src.get(rec["source"], 0) + 1
    return {"docs": n_doc, "chunks": n_chunk, "ends_clean": ends_clean, "by_src": by_src}


def main() -> None:
    ap = argparse.ArgumentParser(description="文境界チャンク分割(CPT向け)")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--target", type=int, default=1300, help="結合の目標文字数")
    ap.add_argument("--hard", type=int, default=1700, help="単独チャンク化する単文の閾値")
    args = ap.parse_args()
    st = process(args.input, args.output, args.target, args.hard)
    print(f"文書 {st['docs']} → チャンク {st['chunks']}")
    print(f"文末で終わるチャンク: {st['ends_clean']}/{st['chunks']} "
          f"({st['ends_clean']/max(st['chunks'],1)*100:.1f}%)")
    for s, c in st["by_src"].items():
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()
