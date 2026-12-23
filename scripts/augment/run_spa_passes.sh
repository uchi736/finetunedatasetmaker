#!/bin/bash
# SPA の拡張を、1 つの型あたりの本数を 1 本ずつ増やしながら回す (どこで止めても全チャンクに同じ本数が行き渡る)。
# 途中で止めても、同じ指定で起動し直せば済んだ分は飛ばして続きから進む。
# 使い方 (コンテナの中、リポジトリの直下で):
#   SRC=... OUT=... DOCS_EXCLUDE=... FROM=1 TO=10 CONC=3 bash scripts/augment/run_spa_passes.sh
# DOCS_EXCLUDE (評価用の除外文書の一覧) は run_spa.py の --docs-exclude にそのまま渡す。読み方は組み立て・SoG と同じ
# (holdout.read_doc_list)。一覧が読めない・コーパスの文書と 1 つも一致しない・除外すると対象の文書がなくなるときは、
# 1 回目の前に止める (2026-12-23。従来は除外後の文書の一覧が空になると、全文書が対象になった)。
set -u
SRC=${SRC:?元のチャンクの jsonl}; OUT=${OUT:?出力の jsonl}
FROM=${FROM:-1}; TO=${TO:-10}; CONC=${CONC:-3}; MIN_CHARS=${MIN_CHARS:-120}
EXTRA_BODY=${EXTRA_BODY:-}
DOCS_EXCLUDE=${DOCS_EXCLUDE:-}
MAX_REJECTS=${MAX_REJECTS:-2}   # 同じ件が 2 回捨てられたら、やり直さない
HERE=$(dirname "$0")
if [ -n "$DOCS_EXCLUDE" ]; then   # 回し始める前に、除外一覧と元のチャンクを run_spa.py と同じ部品で確かめる
  python3 - "$HERE" "$SRC" "$DOCS_EXCLUDE" <<'PY' || { echo "除外一覧または元のチャンクに問題があるため、始めない" >&2; exit 1; }
import sys
sys.path.insert(0, sys.argv[1])
import run_spa as R
C = R.load_chunks(sys.argv[2])
held = R.excluded_docs(C, sys.argv[3])
docs = {c.get("doc") for c in C if c.get("doc")}
print(f"評価用の除外文書: {len(held):,} 文書 (対象の文書 {len(docs - held):,})", flush=True)
PY
fi
for s in $(seq "$FROM" "$TO"); do
  echo "===== $(date '+%F %T') 本数 $s / $TO ====="
  python3 "$HERE/run_spa.py" --src "$SRC" --out "$OUT" --samples "$s" --conc "$CONC" \
    --include-heldout --include-tables --min-chars "$MIN_CHARS" --max-rejects "$MAX_REJECTS" \
    ${DOCS_EXCLUDE:+--docs-exclude "$DOCS_EXCLUDE"} \
    ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} || echo "本数 $s の回が異常終了した (続きは起動し直せば進む)"
done
echo "===== $(date '+%F %T') 終了 ====="
