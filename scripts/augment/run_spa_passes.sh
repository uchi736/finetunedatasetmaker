#!/bin/bash
# SPA の拡張を、1 つの型あたりの本数を 1 本ずつ増やしながら回す (どこで止めても全チャンクに同じ本数が行き渡る)。
# 途中で止めても、同じ指定で起動し直せば済んだ分は飛ばして続きから進む。
# 使い方 (コンテナの中、リポジトリの直下で):
#   SRC=... OUT=... DOCS_EXCLUDE=... FROM=1 TO=10 CONC=3 bash scripts/augment/run_spa_passes.sh
set -u
SRC=${SRC:?元のチャンクの jsonl}; OUT=${OUT:?出力の jsonl}
FROM=${FROM:-1}; TO=${TO:-10}; CONC=${CONC:-3}; MIN_CHARS=${MIN_CHARS:-120}
EXTRA_BODY=${EXTRA_BODY:-}
MAX_REJECTS=${MAX_REJECTS:-2}   # 同じ件が 2 回捨てられたら、やり直さない
DOCS=""
if [ -n "${DOCS_EXCLUDE:-}" ]; then   # 取り置きの文書を除いた文書の一覧を作る
  DOCS=$(python3 - "$SRC" "$DOCS_EXCLUDE" <<'PY'
import json, sys
held = set(open(sys.argv[2], encoding="utf-8").read().split())
docs = []
for l in open(sys.argv[1], encoding="utf-8"):
    d = json.loads(l).get("doc")
    if d and d not in held and d not in docs:
        docs.append(d)
print(",".join(docs))
PY
)
fi
for s in $(seq "$FROM" "$TO"); do
  echo "===== $(date '+%F %T') 本数 $s / $TO ====="
  python3 scripts/augment/run_spa.py --src "$SRC" --out "$OUT" --samples "$s" --conc "$CONC" \
    --include-heldout --include-tables --min-chars "$MIN_CHARS" --max-rejects "$MAX_REJECTS" ${DOCS:+--docs "$DOCS"} \
    ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} || echo "本数 $s の回が異常終了した (続きは起動し直せば進む)"
done
echo "===== $(date '+%F %T') 終了 ====="
