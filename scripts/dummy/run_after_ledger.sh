#!/bin/bash
# 台帳ができたあとの流れ (2026-11-22): 図を描く → 画像にする → 重なりのある図を描き直す → 画像にする → 本文を書く → HTML にまとめる
#   bash scripts/dummy/run_after_ledger.sh data/dummy_main_v3
# API の鍵は、リポジトリの 2 つ上の secrets/anthropic.env (環境変数 ANTHROPIC_ENV_FILE で差し替え可) から渡す。途中で止めても、できた分は残る (もう一度実行すると続きから)
set -u
R=${1:?台帳のある置き場}
cd "$(dirname "$0")/../.."
API="docker run --rm --memory=4g --cpus=3 --user $(id -u):$(id -g) -e HOME=/tmp --env-file ${ANTHROPIC_ENV_FILE:-../../secrets/anthropic.env} -v $PWD:$PWD -w $PWD cpt-pipeline-augment:dev"
PW="docker run --rm --memory=4g --cpus=2 --network none --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:$PWD -w $PWD shots-playwright:1.49"
echo "== 図を描く $(date +%H:%M)";            $API python3 scripts/dummy/gen_figures.py --root $R --workers 6 --budget 12 | tail -4
echo "== 画像にする";                          $PW python scripts/dummy/render_figures.py $R/figs | tail -1
echo "== 重なりのある図を描き直す $(date +%H:%M)"; $API python3 scripts/dummy/gen_figures.py --root $R --fix-layout --workers 6 --max-rounds 3 --budget 6 | tail -3
echo "== 画像にする";                          $PW python scripts/dummy/render_figures.py $R/figs | tail -1
echo "== 本文を書く $(date +%H:%M)";          $API python3 scripts/dummy/gen_docs.py --root $R --provider anthropic --model claude-haiku-5-5 --max-rounds 4 --workers 8 | grep "点検し直した\|^== 終" | cut -c1-200
echo "== 残りをもう一度 $(date +%H:%M)";      $API python3 scripts/dummy/gen_docs.py --root $R --provider anthropic --model claude-haiku-5-5 --max-rounds 4 --workers 8 | grep "点検し直した\|^== 終" | cut -c1-200
echo "== HTML にまとめる $(date +%H:%M)";     python3 scripts/dummy/build_html.py --root $R
python3 scripts/dummy/doc_check.py --root $R | tail -1
