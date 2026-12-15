#!/usr/bin/env bash
# corpus_v2 に足す文書を、corpus_v2 と同じ手順で分ける (2026-11-13)。corpus_v2.jsonl 自体は変えない。
#
#   足す文書                                  置き場 (Markdown)                出力
#   自社技報の隣接 4 分野 235 本              markdown/gihou_adjacent          corpus_v2_add_gihou.jsonl
#   文字層のある法令・告示・通達              markdown/regulation_add          corpus_v2_add_regulation.jsonl
#   画像だけの通達を文字起こししたもの (OCR)  markdown/regulation_ocr          corpus_v2_add_regulation_ocr.jsonl
#
# 前段:
#   技報   : pdf_to_markdown.py --pdf-dir data/output/adjacent_pdfs --out-dir $D/markdown/gihou_adjacent
#   法令   : regulations_add/*.txt を regulation_markdown.py の convert で Markdown に (下の 1.)
#   OCR    : ocr_pdf_to_markdown.py (doc-parser :8770)
# OCR の分は読み誤りを含むので、source を regulation_ocr にして分けておく (学習に入れるかは別に決める)。
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)      # リポジトリの直下
AI_STACK=$(cd "$REPO/../.." && pwd)              # コンテナに同じパスで見せる親の置き場
D=data/output/domain_cpt_corpus
GB_IMAGE=llm-graph-builder-backend:latest
run_gb() { docker run --rm --memory=4g --cpus=2 --network host --entrypoint python \
  -v "$AI_STACK:$AI_STACK" -w "$REPO" "$GB_IMAGE" "$@"; }
cd "$REPO"

# 1. 文字層のある法令 → 見出し付き Markdown (regulation_markdown.py の規則をそのまま使う)
python3 - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "scripts/preprocess")
import regulation_markdown as rm
src = Path("data/output/domain_cpt_corpus/regulations_add")
out = Path("data/output/domain_cpt_corpus/markdown/regulation_add"); out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.txt")):
    md, stat = rm.convert(f.read_text(encoding="utf-8"))
    (out / f"{f.stem}.md").write_text(md, encoding="utf-8")
    print(f.stem, len(md), "字", stat)
PY

# 文字層のある PDF の通達は、技報と同じ pdf_to_markdown.py で Markdown にしたものを合わせる
#   (pdf_to_markdown.py --pdf-dir data/output/add_pdfs_textlayer --out-dir $D/markdown/regulation_add_pdf)
cp -f $D/markdown/regulation_add_pdf/*.md $D/markdown/regulation_add/ 2>/dev/null || true

# 2. Markdown → 見出しの単位のチャンク
run_gb scripts/preprocess/chunk_markdown.py --md-dir $D/markdown/regulation_add --source regulation --out $D/corpus_v2_add_regulation.jsonl
if [ -n "$(ls $D/markdown/regulation_ocr/*.md 2>/dev/null)" ]; then
  # 文字起こしの分は、画像のリンクを落とし HTML の表を行のテキストに直してから分ける
  python3 scripts/preprocess/clean_ocr_markdown.py --src $D/markdown/regulation_ocr --out $D/markdown/regulation_ocr_clean
  run_gb scripts/preprocess/chunk_markdown.py --md-dir $D/markdown/regulation_ocr_clean --source regulation_ocr --out $D/corpus_v2_add_regulation_ocr.jsonl
  # 文字起こしのチャンクのうち文章のものだけを別のファイルに出す。
  #   表 (guards.is_table_chunk)、数式の記号が 5% を超えるもの、JIS に無い字が 1% を超えるものは読み誤りが多いので外す
  python3 - <<'PY'
import json, sys
sys.path.insert(0, "scripts/augment")
import guards
D = "data/output/domain_cpt_corpus/"
def tex(t): return sum(t.count(c) for c in "\\{}$_^") / max(1, len(t))
def non_jis(t):
    cs = [c for c in t if not c.isspace()]
    bad = 0
    for c in cs:
        try: c.encode("cp932")
        except UnicodeEncodeError: bad += 1
    return bad / max(1, len(cs))
kept = total = 0
with open(D + "corpus_v2_add_regulation_ocr_text.jsonl", "w", encoding="utf-8") as out:
    for line in open(D + "corpus_v2_add_regulation_ocr.jsonl", encoding="utf-8"):
        r = json.loads(line); t = r["text"]; total += 1
        if guards.is_table_chunk(t) or tex(t) > 0.05 or non_jis(t) > 0.01:
            continue
        out.write(line); kept += 1
print(f"文字起こしのチャンク {total} のうち文章 {kept} → corpus_v2_add_regulation_ocr_text.jsonl")
PY
fi
run_gb scripts/preprocess/chunk_markdown.py --md-dir $D/markdown/gihou_adjacent --source gihou --out $D/corpus_v2_add_gihou.jsonl
wc -l $D/corpus_v2_add_*.jsonl
