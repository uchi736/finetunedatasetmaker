# -*- coding: utf-8 -*-
"""自社技報PDFをドメイン分類し、ボイラ関連可否を付けてExcel化する。

各PDF (data/input/review_library/vol*/*.pdf) から
  - タイトル: 1ページ目の最大フォント帯スパンをy順に連結
  - 本文: 先頭ページ群のテキスト
を抽出し、重み付きキーワード辞書でルールベース分類する。
GPUホストやAzure DIは使わず、ローカル(PyMuPDF)で完結。

使い方:
    python scripts/analyze/classify_pdf_domains.py
出力:
    data/output/pdf_domains.xlsx  （一覧シート + 集計シート）
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fitz  # PyMuPDF

# 文字化け回避（Windowsコンソール）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "input" / "review_library"
MANIFEST = INPUT_DIR / "manifest.json"
OUT_XLSX = ROOT / "data" / "output" / "pdf_domains.xlsx"

# 本文として読むページ数（先頭から）。分類には十分でメモリ/速度も軽い。
MAX_PAGES = 3

# ----------------------------------------------------------------------------
# ボイラ関連判定（主目的なので独立スコアリング）
#   PRIMARY: ボイラ固有語。1つでも出ればボイラ関連=Yes。
#   SUPPORT: ボイラ文脈で出るが他ドメインにも出る語。単独ではYesにしない
#            （例: 「火力発電」のみ、「脱硝」のみ）。PRIMARY か他SUPPORTとの
#            併用で初めて加点・確証。
#   ※「燃焼」「バーナ」「蒸気タービン」はジェットエンジン/ロケット/ガス
#     エンジン/ガスタービンでも多用される汎用語のため判定語から除外。
#     （ヒットキーワード列には参考として別途残す）
# ----------------------------------------------------------------------------
BOILER_PRIMARY = ["ボイラ", "微粉炭", "循環流動層", "CFB", "過熱器", "火炉",
                  "石炭火力", "石炭焚", "微粉炭焚"]
BOILER_SUPPORT = ["火力発電", "脱硝", "蒸気タービン", "発電用ボイラ", "排熱回収"]
# 参考表示のみ（判定には使わない汎用語）
BOILER_GENERIC = ["燃焼", "バーナ"]

# ----------------------------------------------------------------------------
# ドメイン taxonomy（重み付きキーワード）
# 最高スコアのドメインを「推定ドメイン」とする。
# ----------------------------------------------------------------------------
DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "ボイラ・火力": ["ボイラ", "微粉炭", "循環流動層", "CFB", "過熱器", "火炉",
                     "火力発電", "石炭焚", "バイオマス発電", "ガス化"],
    "航空エンジン": ["ジェットエンジン", "航空エンジン", "ファン", "圧縮機",
                     "タービン翼", "燃焼器", "ターボファン", "F3", "整備"],
    "宇宙・ロケット": ["ロケット", "宇宙", "イプシロン", "推進系", "固体ロケット",
                       "液体ロケット", "人工衛星", "宇宙輸送"],
    "船舶・海洋": ["舶用", "船舶", "操船", "タグボート", "船", "海洋", "推進器",
                   "舶用機関", "無人機", "観測"],
    "過給機(車両)": ["過給機", "ターボチャージャ", "車両用", "自動車", "VG"],
    "産業システム・機械": ["産業機械", "圧縮機", "ポンプ", "原動機", "回転機械",
                           "生産設備", "搬送", "ラインシミュレーション", "工場"],
    "物流・パーキング": ["物流", "パーキング", "立体駐車場", "搬送システム",
                         "マテリアルハンドリング", "倉庫", "AGV"],
    "環境(脱硝・CCS・カーボン)": ["脱硝", "脱硫", "CO2", "二酸化炭素", "CCS",
                                  "カーボンニュートラル", "排ガス処理", "回収"],
    "資源エネルギー(LNG・水素・アンモニア)": ["LNG", "水素", "アンモニア", "燃料",
                                              "貯蔵", "気化器", "再生可能", "電池"],
    "橋梁・社会基盤": ["橋梁", "橋", "鋼構造", "免震", "耐震", "インフラ",
                       "高速道路", "道路", "建設", "土木"],
    "原子力": ["原子力", "原発", "廃炉", "使用済燃料", "放射性", "格納容器"],
    "材料・鋳鍛造": ["鋳造", "鍛造", "溶接", "材料", "金属", "合金", "熱処理",
                     "表面処理", "コーティング"],
    "DX・AI": ["AI", "機械学習", "ディープラーニング", "デジタル", "DX", "IoT",
               "データ", "シミュレーション", "デジタルツイン", "レーダ"],
}

# 「その他（非記事）」を寄せるためのタイトルパターン
NON_ARTICLE_TITLE = re.compile(r"発刊|発行|目次|巻頭言|よせて|奥付|編集後記|お知らせ|CONTENTS", re.I)

VOL_NO_RE = re.compile(r"vol(\d+)_no(\d+)", re.I)


def count_kw(text: str, keywords: list[str]) -> tuple[int, list[str]]:
    """キーワード総出現回数とヒットキーワード一覧を返す。"""
    total = 0
    hits = []
    for kw in keywords:
        c = text.count(kw)
        if c:
            total += c
            hits.append(f"{kw}({c})")
    return total, hits


def extract_title(page: "fitz.Page") -> str:
    """1ページ目の最大フォント帯スパンをy座標順に連結してタイトル化。"""
    spans = []
    for b in page.get_text("dict").get("blocks", []):
        for line in b.get("lines", []):
            for s in line.get("spans", []):
                t = s["text"].strip()
                if t:
                    spans.append((round(s["size"], 1), s["bbox"][1], t))
    if not spans:
        return ""
    mx = max(s[0] for s in spans)
    big = [t for sz, y, t in sorted(spans, key=lambda x: x[1]) if sz >= mx - 0.3]
    title = " ".join(big)
    return re.sub(r"\s+", " ", title).strip()[:120]


def load_year_map() -> dict[tuple[str, str], str]:
    """manifest.json から (volume, number) -> year の対応表を作る。"""
    ymap: dict[tuple[str, str], str] = {}
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for issue in data.get("issues", []):
            vol = str(issue.get("volume", "")).strip()
            num = str(issue.get("number", "")).strip()
            year = str(issue.get("year", "")).strip()
            if vol and num:
                ymap[(vol, num)] = year
    except Exception as e:  # 年が無くても致命的でない
        print(f"[warn] manifest読込失敗: {e}")
    return ymap


def classify(title: str, body: str) -> dict:
    """タイトル+本文からドメイン/ボイラ判定を算出。"""
    # タイトルは重み付けして強調（主題が出やすい）
    text = (title + " ") * 3 + body

    # ボイラ独立スコア
    prim_n, prim_hits = count_kw(text, BOILER_PRIMARY)
    sup_n, sup_hits = count_kw(text, BOILER_SUPPORT)
    gen_n, gen_hits = count_kw(text, BOILER_GENERIC)
    boiler_score = prim_n * 3 + sup_n * 1
    boiler_occ = text.count("ボイラ")  # 「ボイラー」も部分一致
    # 判定: ボイラ固有語(PRIMARY)が1語でも出ればYes。
    #      SUPPORT(火力発電/脱硝/蒸気タービン等)は他ドメイン(ガスタービン等)
    #      でも出るため単独/複数でもトリガーにしない（ボイラスコアの加点のみ）。
    is_boiler = prim_n > 0
    strong_hits, med_hits = prim_hits, sup_hits  # 下流の表示用エイリアス
    strong_n = prim_n

    # ドメインスコア
    scores: dict[str, int] = {}
    domain_hits: dict[str, list[str]] = {}
    for dom, kws in DOMAIN_KEYWORDS.items():
        n, hits = count_kw(text, kws)
        if n:
            scores[dom] = n
            domain_hits[dom] = hits

    if NON_ARTICLE_TITLE.search(title) or len(body) < 300:
        domain = "その他(非記事)"
    elif strong_n > 0:
        # 強ボイラキーワードがあればボイラ・火力を優先
        domain = "ボイラ・火力"
    elif scores:
        domain = max(scores, key=lambda d: scores[d])
    else:
        domain = "その他"

    boiler_hits = strong_hits + med_hits
    ref = (" / 参考:" + ",".join(gen_hits)) if gen_hits else ""
    hit_kw = (", ".join(boiler_hits) or ", ".join(domain_hits.get(domain, []))) + ref
    return {
        "domain": domain,
        "is_boiler": "Yes" if is_boiler else "No",
        "boiler_score": boiler_score,
        "boiler_occ": boiler_occ,
        "hit_keywords": hit_kw,
    }


def process_pdf(path: Path, ymap: dict) -> dict | None:
    m = VOL_NO_RE.search(path.parent.name)
    vol = m.group(1) if m else ""
    no = m.group(2) if m else ""
    year = ymap.get((vol, no), "")
    try:
        doc = fitz.open(path)
    except Exception as e:
        print(f"[warn] open失敗 {path.name}: {e}")
        return None
    try:
        title = extract_title(doc[0]) if doc.page_count else ""
        body = "".join(doc[i].get_text() for i in range(min(MAX_PAGES, doc.page_count)))
    finally:
        doc.close()
    info = classify(title, body)
    return {
        "巻": int(vol) if vol else "",
        "号": int(no) if no else "",
        "発行年": year,
        "ファイル名": path.name,
        "タイトル": title,
        "推定ドメイン": info["domain"],
        "ボイラ関連": info["is_boiler"],
        "ボイラスコア": info["boiler_score"],
        "ボイラ出現回数": info["boiler_occ"],
        "ヒットキーワード": info["hit_keywords"],
        "文字数": len(body),
    }


def write_excel(rows: list[dict]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    # --- シート1: 一覧 ---
    ws = wb.active
    ws.title = "一覧"
    headers = ["巻", "号", "発行年", "ファイル名", "タイトル", "推定ドメイン",
               "ボイラ関連", "ボイラスコア", "ボイラ出現回数", "ヒットキーワード", "文字数"]
    ws.append(headers)
    head_fill = PatternFill("solid", fgColor="305496")
    for c in range(1, len(headers) + 1):
        cell = ws.cell(1, c)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.alignment = Alignment(vertical="center")

    yes_fill = PatternFill("solid", fgColor="FCE4D6")
    rows_sorted = sorted(rows, key=lambda r: (r["巻"] or 0, r["号"] or 0, r["ファイル名"]))
    for r in rows_sorted:
        ws.append([r[h] for h in headers])
        if r["ボイラ関連"] == "Yes":
            for c in range(1, len(headers) + 1):
                ws.cell(ws.max_row, c).fill = yes_fill

    widths = [5, 5, 8, 16, 42, 24, 9, 10, 12, 40, 8]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"

    # --- シート2: 集計 ---
    ws2 = wb.create_sheet("集計")
    total = len(rows)
    yes = sum(1 for r in rows if r["ボイラ関連"] == "Yes")

    def section(title_row):
        ws2.append([title_row])
        ws2.cell(ws2.max_row, 1).font = Font(bold=True, size=12)

    section("■ ボイラ関連サマリ")
    ws2.append(["総PDF数", total])
    ws2.append(["ボイラ関連 Yes", yes, f"{yes/total*100:.1f}%" if total else ""])
    ws2.append(["ボイラ関連 No", total - yes,
                f"{(total-yes)/total*100:.1f}%" if total else ""])
    ws2.append([])

    section("■ ドメイン別件数")
    ws2.append(["ドメイン", "件数", "うちボイラYes"])
    dom_cnt = Counter(r["推定ドメイン"] for r in rows)
    dom_yes = Counter(r["推定ドメイン"] for r in rows if r["ボイラ関連"] == "Yes")
    for dom, cnt in dom_cnt.most_common():
        ws2.append([dom, cnt, dom_yes.get(dom, 0)])
    ws2.append([])

    section("■ 巻号別ボイラ件数")
    ws2.append(["巻", "号", "発行年", "PDF数", "ボイラYes"])
    by_issue_total = defaultdict(int)
    by_issue_yes = defaultdict(int)
    issue_year = {}
    for r in rows:
        key = (r["巻"], r["号"])
        by_issue_total[key] += 1
        issue_year[key] = r["発行年"]
        if r["ボイラ関連"] == "Yes":
            by_issue_yes[key] += 1
    for key in sorted(by_issue_total, key=lambda k: (k[0] or 0, k[1] or 0)):
        ws2.append([key[0], key[1], issue_year.get(key, ""),
                    by_issue_total[key], by_issue_yes.get(key, 0)])

    for col, w in [("A", 26), ("B", 10), ("C", 14), ("D", 10), ("E", 10)]:
        ws2.column_dimensions[col].width = w

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)


def main() -> None:
    pdfs = sorted(INPUT_DIR.glob("vol*/*.pdf"))
    print(f"対象PDF: {len(pdfs)}件")
    ymap = load_year_map()

    rows = []
    failed = []
    for i, p in enumerate(pdfs, 1):
        row = process_pdf(p, ymap)
        if row is None:
            failed.append(p.name)
            continue
        rows.append(row)
        if i % 100 == 0:
            print(f"  {i}/{len(pdfs)} 処理済み")

    write_excel(rows)

    total = len(rows)
    yes = sum(1 for r in rows if r["ボイラ関連"] == "Yes")
    print("\n=== 完了 ===")
    print(f"処理成功: {total}件 / 抽出失敗: {len(failed)}件")
    if failed:
        print("  失敗:", ", ".join(failed[:20]), ("..." if len(failed) > 20 else ""))
    print(f"ボイラ関連 Yes: {yes}件 ({yes/total*100:.1f}%)" if total else "")
    print("ドメイン別:")
    for dom, cnt in Counter(r["推定ドメイン"] for r in rows).most_common():
        print(f"  {dom}: {cnt}")
    print(f"\n出力: {OUT_XLSX}")


if __name__ == "__main__":
    main()
