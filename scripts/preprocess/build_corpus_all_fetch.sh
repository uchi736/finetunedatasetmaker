#!/usr/bin/env bash
# 原文の対象を「全部」に広げるための取得と変換 (2026-11-14、ユーザーの決定「個人の検証なので全部含める」)。
#
#   1. 自社技報の残り: 取得済み 1,027 本のうち未使用で、記事であるもの → data/output/rest_pdfs (リンク)
#   2. 三菱重工技報の火力関連 295 記事を取得 → data/input/third_party/mhi_review
#        robots.txt は検索結果のページだけを禁止。間隔 4 秒で 1 本ずつ取る。取得元は _download.tsv に残す
#        利用条件は私的使用の範囲まで・営利目的は禁止 (data/rights/terms_20261114/mhi_conditions.txt)。
#        個人の検証に限って使い、このデータと学習済みモデルを業務や社外に出さない (権利の区分 third_party)
#   3. 2 つとも pdf_to_markdown.py で見出し付き Markdown にする (Nemotron Parse :8022、GPU の起動は無し)
#
# チャンク分け・権利の台帳への追記・コーパスの組み立ては、この後に別に行う。
# 済みの PDF は飛ばすので、途中で止めても続きから進む。
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)      # リポジトリの直下
AI_STACK=$(cd "$REPO/../.." && pwd)              # コンテナに同じパスで見せる親の置き場
D=data/output/domain_cpt_corpus
GB_IMAGE=llm-graph-builder-backend:latest
run_gb() { docker run --rm --memory=4g --cpus=2 --network host --entrypoint python \
  -v "$AI_STACK:$AI_STACK" -w "$REPO" "$GB_IMAGE" "$@"; }
cd "$REPO"

echo "== 1. 自社技報の残りを並べる $(date '+%F %T')"
python3 - <<'PY'
import os, re
from pathlib import Path
import openpyxl
ROOT = Path.cwd()  # 上の cd "$REPO" により、リポジトリの直下
# 使用済みかどうかは「巻号_記事番号」で見る (題の切り詰め方が置き場ごとに違い、名前の全体では一致しない)
key = lambda n: "_".join(n.split("_")[:2])
used = {key(p.name) for d in ("boiler_pdfs", "adjacent_pdfs") for p in (ROOT / "data/output" / d).glob("*.pdf")}
out = ROOT / "data/output/rest_pdfs"; out.mkdir(exist_ok=True)
rows = list(openpyxl.load_workbook(ROOT / "data/output/pdf_domains.xlsx", read_only=True).active.iter_rows(values_only=True))
hdr = rows[0]; ix = {h: i for i, h in enumerate(hdr)}
n = skip_used = skip_non = miss = 0
index = ["ファイル名\t巻号\t分野\t元タイトル\t字数(6月の抽出)"]
for r in rows[1:]:
    vol, no, fn, title, dom = r[ix["巻"]], r[ix["号"]], r[ix["ファイル名"]], r[ix["タイトル"]] or "", r[ix["推定ドメイン"]]
    name = f"v{vol}n{no}_{fn[:2]}_{re.sub(r'[/\\\\\\s]+', '', str(title))[:60]}.pdf"
    if key(name) in used:
        skip_used += 1; continue
    if dom == "その他(非記事)":
        skip_non += 1; continue
    src = ROOT / "data/input/review_library" / f"vol{vol}_no{no}" / fn
    if not src.exists():
        miss += 1; continue
    dst = out / name
    if not dst.exists():
        os.symlink(src, dst)
    index.append(f"{name}\t巻{vol}号{no}\t{dom}\t{title}\t{r[ix['文字数']]}")
    n += 1
(out / "_INDEX.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
print(f"残りの記事 {n} 本 / 使用済み {skip_used} / 記事でない {skip_non} / 元ファイルなし {miss}")
PY

echo "== 2. 三菱重工技報 (火力関連) を取得 $(date '+%F %T')"
python3 - <<'PY'
import csv, re, subprocess, time
from pathlib import Path
ROOT = Path.cwd()  # 上の cd "$REPO" により、リポジトリの直下
out = ROOT / "data/input/third_party/mhi_review"; out.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(ROOT / "data/input/external_sources_survey_20261113/mhi.tsv", encoding="utf-8"), delimiter="\t")
        if r["火力関連"] == "1" and r["URL(和文PDF)"].startswith("http")]
log = open(out / "_download.tsv", "a", encoding="utf-8")
got = skip = fail = 0
for r in rows:
    m = re.match(r"Vol\.(\d+) No\.(\d+)", r["巻号"])
    num = Path(r["URL(和文PDF)"]).stem
    title = re.sub(r"[/\\\s]+", "", r["題"])[:60]
    dst = out / f"mhi_v{m.group(1)}n{m.group(2)}_{num}_{title}.pdf"
    if dst.exists() and dst.stat().st_size > 10000:
        skip += 1; continue
    rc = subprocess.run(["curl", "-fsSL", "-m", "120", "--retry", "2", "-A", "Mozilla/5.0 (compatible; research-fetch)",
                         "-o", str(dst), r["URL(和文PDF)"]]).returncode
    ok = rc == 0 and dst.exists() and dst.read_bytes()[:4] == b"%PDF"
    if ok:
        got += 1
        log.write("\t".join([dst.name, r["巻号"], r["発行年"], r["区分"], r["題"], r["URL(和文PDF)"], time.strftime("%Y-%m-%d")]) + "\n"); log.flush()
    else:
        fail += 1
        dst.unlink(missing_ok=True)
        print("  取得失敗:", r["URL(和文PDF)"], "rc", rc, flush=True)
    time.sleep(4)
print(f"対象 {len(rows)} / 取得 {got} / 済み {skip} / 失敗 {fail}")
PY

echo "== 3a. 自社技報の残りを Markdown に $(date '+%F %T')"
run_gb scripts/preprocess/pdf_to_markdown.py --pdf-dir data/output/rest_pdfs --out-dir $D/markdown/gihou_rest 2>&1 | grep -v ' - INFO - \|^INFO' | tail -4
echo "== 3b. 三菱重工技報を Markdown に $(date '+%F %T')"
run_gb scripts/preprocess/pdf_to_markdown.py --pdf-dir data/input/third_party/mhi_review --out-dir $D/markdown/third_mhi 2>&1 | grep -v ' - INFO - \|^INFO' | tail -4
echo "== 完了 $(date '+%F %T')  gihou_rest $(ls $D/markdown/gihou_rest/*.md 2>/dev/null | wc -l) 本 / third_mhi $(ls $D/markdown/third_mhi/*.md 2>/dev/null | wc -l) 本"
