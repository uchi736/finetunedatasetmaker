# -*- coding: utf-8 -*-
"""見出し付き Markdown を、見出しの単位でチャンクに分ける (2026-11-13)。

分割は Graph Builder の「見出しパンくず付き分割」(backend/src/create_chunks.py の
split_markdown_with_breadcrumbs) をそのまま使う。専用の分割器は作らない。
  - 見出し (章・節・条) の単位で切り、各チャンクの 1 行目に [文書名 > 章 > 節 > 条] を付ける
  - 長い条は段落・行・文の切れ目で分け、続きのチャンクにも同じパンくずを付ける
  - 短すぎる条 (既定 80 トークン未満) は同じ章の隣のチャンクに寄せる

このスクリプトが足すもの:
  - 続きのチャンクに、その条の最初の 1 文を head として持たせる
    (表や列挙の途中から始まるチャンクで主文が分からなくなり、書き換えで意味が反転したため)
  - 長さは学習するモデルのトークナイザで数える (--tokenizer)
  - 出力の本文では見出しの印 (#) を外す (学習文に Markdown の記法を残さない)

Graph Builder の backend のイメージで動かす (分割の実装と依存をそのまま使うため):
  (リポジトリの直下で実行する。AI_STACK はリポジトリの 2 つ上の置き場で、コンテナにも同じパスで見せる: AI_STACK=$(cd ../.. && pwd))
  docker run --rm --memory=4g --cpus=2 --entrypoint python \
    -v "$AI_STACK:$AI_STACK" -w "$PWD" \
    llm-graph-builder-backend:latest scripts/preprocess/chunk_markdown.py \
    --md-dir data/output/domain_cpt_corpus/markdown/regulation --source regulation \
    --out data/output/domain_cpt_corpus/corpus_v2_regulation.jsonl

出力: {"text", "source", "doc", "title", "section", "part", "head"} の JSONL
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# リポジトリの 2 つ上 (AI_STACK) にある Graph Builder と共有のモデル置き場を既定にする
AI_STACK = ROOT.parents[1]
GB_BACKEND = os.getenv("GB_BACKEND", str(AI_STACK / "llm-graph-builder" / "backend"))
DEFAULT_TOKENIZER = str(AI_STACK / "shared/models/hub/models--google--gemma-4-12B-it"
                       / "snapshots/12ace6d648d72bd41519e140f1185f34d38c7e3d/tokenizer.json")


def first_sentence(body: str, limit: int = 300) -> str:
    """見出しの行を除いた本文の最初の 1 文。"""
    lines = [l for l in body.split("\n") if l.strip() and not l.lstrip().startswith("#")]
    text = " ".join(lines)
    m = re.search(r"^.{5,}?。", text)
    return (m.group(0) if m else text)[:limit].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-dir", required=True)
    ap.add_argument("--source", required=True, help="regulation / gihou")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024, help="1 チャンクの上限 (トークン)")
    ap.add_argument("--min", type=int, default=80, help="これ未満の節は隣に寄せる (トークン)")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    args = ap.parse_args()

    os.environ["CHUNK_TOKENIZER"] = args.tokenizer
    os.environ["MARKDOWN_MIN_CHUNK_TOKENS"] = str(args.min)
    os.environ.setdefault("MARKDOWN_BREADCRUMB_TITLE", "true")
    sys.path.insert(0, GB_BACKEND)
    sys.path.insert(0, str(ROOT / "scripts" / "augment"))
    import guards
    from langchain_core.documents import Document
    from src.create_chunks import CreateChunksofDocument, chunk_length_function

    length = chunk_length_function()
    out = open(args.out, "w", encoding="utf-8")
    total = cont = 0
    sizes = []
    for md in sorted(Path(args.md_dir).glob("*.md")):
        title = guards.title_for({"doc": md.stem})
        doc = Document(page_content=md.read_text(encoding="utf-8"),
                       metadata={"title": title, "markdown_strict": True})
        chunks = CreateChunksofDocument([doc], None).split_markdown_with_breadcrumbs(args.size, 0, unlimited=True)
        prev_section, part, head = None, 0, ""
        for ch in chunks:
            text = ch.page_content
            section = ch.metadata.get("section", "")
            body = text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text
            if section == prev_section:
                part += 1
            else:
                prev_section, part, head = section, 0, first_sentence(body)
            # 学習文では Markdown の見出しの印 (#) を外し、見出しは普通の行として残す
            text = re.sub(r"(?m)^ {0,3}#{1,6}[ \t]+", "", text)
            rec = {"text": text, "source": args.source, "doc": md.stem, "title": title,
                   "section": section, "part": part}
            if part > 0 and head:
                rec["head"] = head
                cont += 1
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += 1
            sizes.append(length(text))
        print(f"{md.stem[:28]:28} {len(chunks):5} チャンク", flush=True)
    out.close()
    sizes.sort()
    print(f"合計 {total} チャンク / 続きのチャンク {cont} / トークン 中央値 {sizes[len(sizes)//2]} "
          f"90%点 {sizes[int(len(sizes)*0.9)]} 最大 {sizes[-1]} → {args.out}")


if __name__ == "__main__":
    main()
