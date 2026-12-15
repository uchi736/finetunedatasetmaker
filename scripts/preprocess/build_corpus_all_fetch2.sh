#!/usr/bin/env bash
# 原文の対象を「全部」に広げる取得と変換の 2 便目 (2026-11-14、ユーザーの決定「質は最後にチェック」)。
#
#   1. 日立評論の火力関連 381 記事を取得 → data/input/third_party/hitachi_hyoron
#        robots.txt は無い (404)。間隔 4 秒で 1 本ずつ。取得元は _download.tsv に残す
#        2004 年以前の号は紙面の画像に OCR の文字層を付けたもので、読み誤りを含む。ここではふるわずに全部入れる
#        利用条件は私的使用の範囲まで。個人の検証に限る (権利の区分 third_party)
#   2. 自社技報のうち記事でないもの (巻頭言・目次など) を並べる → data/output/rest_nonarticle_pdfs
#   3. 1 便目 (build_corpus_all_fetch.sh) の変換が終わるのを待ってから、2 つを Markdown にする
#
# 質のふるい (読み誤りの多いチャンク、記事でないページ) は、コーパスを組み立てた後にまとめて行う。
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)      # リポジトリの直下
AI_STACK=$(cd "$REPO/../.." && pwd)              # コンテナに同じパスで見せる親の置き場
D=data/output/domain_cpt_corpus
GB_IMAGE=llm-graph-builder-backend:latest
run_gb() { docker run --rm --memory=4g --cpus=2 --network host --entrypoint python \
  -v "$AI_STACK:$AI_STACK" -w "$REPO" "$GB_IMAGE" "$@"; }
cd "$REPO"

echo "== 1. 日立評論 (火力関連) を取得 $(date '+%F %T')"
python3 - <<'PY'
import csv, re, subprocess, time
from pathlib import Path
ROOT = Path.cwd()  # 上の cd "$REPO" により、リポジトリの直下
out = ROOT / "data/input/third_party/hitachi_hyoron"; out.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(ROOT / "data/input/external_sources_survey_20261113/hitachi.tsv", encoding="utf-8"), delimiter="\t")
        if r["火力関連"] == "1" and r["URL"].startswith("http")]
log = open(out / "_download.tsv", "a", encoding="utf-8")
got = skip = fail = 0
for r in rows:
    stem = Path(r["URL"]).stem                      # 2013_05_02 など
    title = re.sub(r"[/\\\s]+", "", r["題"])[:60]
    dst = out / f"hitachi_{stem}_{title}.pdf"
    if dst.exists() and dst.stat().st_size > 10000:
        skip += 1; continue
    rc = subprocess.run(["curl", "-fsSL", "-m", "180", "--retry", "2", "-A", "Mozilla/5.0 (compatible; research-fetch)",
                         "-o", str(dst), r["URL"]]).returncode
    ok = rc == 0 and dst.exists() and dst.read_bytes()[:4] == b"%PDF"
    if ok:
        got += 1
        log.write("\t".join([dst.name, r["巻号"], r["発行年"], r["節・種別"], r["題"], r["URL"], time.strftime("%Y-%m-%d")]) + "\n"); log.flush()
    else:
        fail += 1
        dst.unlink(missing_ok=True)
        print("  取得失敗:", r["URL"], "rc", rc, flush=True)
    time.sleep(4)
print(f"対象 {len(rows)} / 取得 {got} / 済み {skip} / 失敗 {fail}")
PY

echo "== 2. 自社技報の記事でないものを並べる $(date '+%F %T')"
python3 - <<'PY'
import os, re
from pathlib import Path
import openpyxl
ROOT = Path.cwd()  # 上の cd "$REPO" により、リポジトリの直下
out = ROOT / "data/output/rest_nonarticle_pdfs"; out.mkdir(exist_ok=True)
rows = list(openpyxl.load_workbook(ROOT / "data/output/pdf_domains.xlsx", read_only=True).active.iter_rows(values_only=True))
ix = {h: i for i, h in enumerate(rows[0])}
n = 0
index = ["ファイル名\t巻号\t分野\t元タイトル\t字数(6月の抽出)"]
for r in rows[1:]:
    if r[ix["推定ドメイン"]] != "その他(非記事)":
        continue
    vol, no, fn, title = r[ix["巻"]], r[ix["号"]], r[ix["ファイル名"]], r[ix["タイトル"]] or ""
    src = ROOT / "data/input/review_library" / f"vol{vol}_no{no}" / fn
    if not src.exists():
        continue
    name = f"v{vol}n{no}_{fn[:2]}_{re.sub(r'[/\\\\\\s]+', '', str(title))[:60]}.pdf"
    if not (out / name).exists():
        os.symlink(src, out / name)
    index.append(f"{name}\t巻{vol}号{no}\tその他(非記事)\t{title}\t{r[ix['文字数']]}")
    n += 1
(out / "_INDEX.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
print(f"記事でないもの {n} 本")
PY

echo "== 3. 1 便目の変換を待つ $(date '+%F %T')"
while pgrep -f "scripts/preprocess/build_corpus_all_fetch.sh" >/dev/null; do sleep 60; done
echo "== 3a. 日立評論を Markdown に $(date '+%F %T')"
run_gb scripts/preprocess/pdf_to_markdown.py --pdf-dir data/input/third_party/hitachi_hyoron --out-dir $D/markdown/third_hitachi 2>&1 | grep -v ' - INFO - \|^INFO' | tail -4
echo "== 3b. 自社技報の記事でないものを Markdown に $(date '+%F %T')"
run_gb scripts/preprocess/pdf_to_markdown.py --pdf-dir data/output/rest_nonarticle_pdfs --out-dir $D/markdown/gihou_nonarticle 2>&1 | grep -v ' - INFO - \|^INFO' | tail -4
echo "== 完了 $(date '+%F %T')  third_hitachi $(ls $D/markdown/third_hitachi/*.md 2>/dev/null | wc -l) 本 / gihou_nonarticle $(ls $D/markdown/gihou_nonarticle/*.md 2>/dev/null | wc -l) 本"
