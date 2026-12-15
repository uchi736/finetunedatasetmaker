#!/usr/bin/env bash
# 学習用コーパスを、見出し (章・節・条) の単位で分け直す (corpus_v2.jsonl、2026-11-13)。
#
#   1. 法令のテキスト → 見出し付き Markdown            regulation_markdown.py
#   2. 技報の PDF → 見出し付き Markdown                 pdf_to_markdown.py  (Graph Builder の変換器 + Nemotron Parse :8022)
#   3. Markdown → 見出しの単位のチャンク                chunk_markdown.py   (Graph Builder の見出しパンくず付き分割)
#   4. 法令と技報をつなげて corpus_v2.jsonl
#
# 2 と 3 は Graph Builder の backend のイメージで動かす (変換器と分割の実装をそのまま使うため)。GPU は使わない。
# 2 は 138 本で 1 時間強。済みの PDF は飛ばすので、途中で止めても続きから進む。
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)      # リポジトリの直下
AI_STACK=$(cd "$REPO/../.." && pwd)              # コンテナに同じパスで見せる親の置き場
D=data/output/domain_cpt_corpus
GB_IMAGE=llm-graph-builder-backend:latest
run_gb() { docker run --rm --memory=4g --cpus=2 --network host --entrypoint python \
  -v "$AI_STACK:$AI_STACK" -w "$REPO" "$GB_IMAGE" "$@"; }
cd "$REPO"

python3 scripts/preprocess/regulation_markdown.py
run_gb scripts/preprocess/pdf_to_markdown.py --pdf-dir data/output/boiler_pdfs --out-dir $D/markdown/gihou
run_gb scripts/preprocess/chunk_markdown.py --md-dir $D/markdown/regulation --source regulation --out $D/corpus_v2_regulation.jsonl
run_gb scripts/preprocess/chunk_markdown.py --md-dir $D/markdown/gihou --source gihou --out $D/corpus_v2_gihou.jsonl
cat $D/corpus_v2_regulation.jsonl $D/corpus_v2_gihou.jsonl > $D/corpus_v2.jsonl
wc -l $D/corpus_v2_regulation.jsonl $D/corpus_v2_gihou.jsonl $D/corpus_v2.jsonl
