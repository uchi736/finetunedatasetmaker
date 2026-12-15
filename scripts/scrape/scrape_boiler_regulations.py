# -*- coding: utf-8 -*-
"""ボイラ・圧力容器ドメインの公開法令データをスクレイピングする。

対象は boiler_data_sources.xlsx で「学習利用=○」とされた著作権対象外の
法令・告示・通達のみ（著作権法13条で著作権の対象外）。
JIS/協会規格/ASME 等の「×=要許諾」は対象外（取得しない）。

取得方式:
  - egov : e-Gov 法令API v2（名称→法令ID解決 → 全文ツリー → プレーンテキスト化）
  - mhlw : 厚労省 t_doc ページ（告示本文がHTML直書き）→ bs4でテキスト抽出
  - pdf  : 直リンクPDF（通達・METI内規）→ PyMuPDFでテキスト抽出
  - meti_hub : 改正お知らせページ（最新解釈PDFへのリンク集）→ 参照用にリンク抽出

出力:
  data/input/boiler_regulations/raw/   原本 (.json / .html / .pdf)
  data/input/boiler_regulations/text/  抽出テキスト (.txt)
  data/input/boiler_regulations/catalog.tsv  取得台帳
  data/input/boiler_regulations/scrape.log

使い方:
  python scripts/scrape/scrape_boiler_regulations.py
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF
from bs4 import BeautifulSoup

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "input" / "boiler_regulations"
RAW = OUT / "raw"
TEXT = OUT / "text"
CATALOG = OUT / "catalog.tsv"
LOG = OUT / "scrape.log"

UA = {"User-Agent": "Mozilla/5.0 (research; boiler CPT dataset; contact: internal)"}
EGOV_API = "https://laws.e-gov.go.jp/api/2"
SLEEP = 1.0  # 礼儀（連続アクセス間隔）

# ---------------------------------------------------------------------------
# 取得対象（学習利用=○ のみ）。law_id既知のものは直接、未知は title で解決。
# ---------------------------------------------------------------------------
TARGETS = [
    # --- e-Gov 法令API ---
    {"no": 1,  "slug": "anewho",        "name": "労働安全衛生法",
     "kind": "egov", "title": "労働安全衛生法"},
    {"no": 2,  "slug": "boiler_anzen",  "name": "ボイラー及び圧力容器安全規則",
     "kind": "egov", "law_id": "347M50002000033"},
    {"no": 8,  "slug": "kagi_shorei",   "name": "発電用火力設備に関する技術基準を定める省令",
     "kind": "egov", "title": "発電用火力設備に関する技術基準を定める省令"},
    {"no": 11, "slug": "kouatsu_gas_ho", "name": "高圧ガス保安法",
     "kind": "egov", "title": "高圧ガス保安法"},
    {"no": 11, "slug": "ippan_kisoku",  "name": "一般高圧ガス保安規則",
     "kind": "egov", "title": "一般高圧ガス保安規則"},
    {"no": 12, "slug": "kagi_komoku",   "name": "発電用火力設備に関する技術基準の細目を定める告示",
     "kind": "egov", "title": "発電用火力設備に関する技術基準の細目を定める告示"},
    {"no": 14, "slug": "youki_hoan",    "name": "容器保安規則",
     "kind": "egov", "law_id": "341M50000400050"},
    {"no": 15, "slug": "taiki_ho",      "name": "大気汚染防止法",
     "kind": "egov", "law_id": "343AC0000000097"},
    {"no": 15, "slug": "taiki_kisoku",  "name": "大気汚染防止法施行規則",
     "kind": "egov", "title": "大気汚染防止法施行規則"},
    {"no": 6,  "slug": "kani_boiler",   "name": "簡易ボイラー等構造規格",
     "kind": "egov", "title": "簡易ボイラー等構造規格"},
    # --- 厚労省 t_doc（告示HTML） ---
    {"no": 3,  "slug": "boiler_kouzou", "name": "ボイラー構造規格",
     "kind": "mhlw", "url": "https://www.mhlw.go.jp/web/t_doc?dataId=74aa4863&dataType=0&pageNo=1"},
    {"no": 4,  "slug": "atsuyoki_kouzou", "name": "圧力容器構造規格",
     "kind": "mhlw", "url": "https://www.mhlw.go.jp/web/t_doc?dataId=74aa4862&dataType=0&pageNo=1"},
    {"no": 5,  "slug": "kogata_boiler_kouzou", "name": "小型ボイラー及び小型圧力容器構造規格",
     "kind": "mhlw", "url": "https://www.mhlw.go.jp/web/t_doc?dataId=74058000&dataType=0&pageNo=1"},
    # --- 直リンクPDF（通達・METI内規） ---
    {"no": 7,  "slug": "tsutatsu_0430004", "name": "ボイラー構造規格及び圧力容器構造規格の全部改正について(基発第0430004号)",
     "kind": "pdf", "url": "http://www.joshrc.org/files/20030430-004.pdf"},
    {"no": 9,  "slug": "kagi_kaishaku", "name": "発電用火力設備の技術基準の解釈(内規)",
     "kind": "pdf", "url": "https://www.meti.go.jp/policy/safety_security/industrial_safety/law/files/221214kagikaisyaku.pdf"},
    # --- METI 改正お知らせ（最新解釈PDFリンク集・参照用） ---
    {"no": 10, "slug": "meti_oshirase", "name": "技術基準の解釈 改正お知らせページ(リンク集)",
     "kind": "meti_hub", "url": "https://www.meti.go.jp/policy/safety_security/industrial_safety/oshirase/2024/03/20240315.html"},
]

log_lines: list[str] = []


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line)
    log_lines.append(line)


def fetch(url: str, timeout: int = 60, retries: int = 2) -> bytes:
    last = None
    for i in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa
            last = e
            log(f"  retry {i+1}/{retries} ({type(e).__name__}) {url}")
            time.sleep(2.0 * (i + 1))
    raise last  # type: ignore


# ---------------------------------------------------------------------------
# e-Gov 法令全文ツリー → プレーンテキスト
# ---------------------------------------------------------------------------
BLOCK_TAGS = {
    "LawTitle", "Chapter", "ChapterTitle", "Section", "SectionTitle",
    "Article", "ArticleTitle", "ArticleCaption", "Paragraph", "ParagraphNum",
    "Item", "ItemTitle", "Subitem1", "Subitem1Title", "Subitem2",
    "Sentence", "ListSentence", "Remarks", "SupplProvision",
    "SupplProvisionLabel", "TableStruct", "EnactStatement",
}


def tree_to_text(node, out: list[str]) -> None:
    if isinstance(node, str):
        s = node.strip()
        if s:
            out.append(s)
        return
    if not isinstance(node, dict):
        return
    tag = node.get("tag", "")
    if tag in BLOCK_TAGS:
        out.append("\n")
    for c in node.get("children", []) or []:
        tree_to_text(c, out)


def egov_resolve(title: str) -> str | None:
    q = urllib.parse.quote(title)
    data = json.loads(fetch(f"{EGOV_API}/laws?law_title={q}&limit=10", timeout=30).decode("utf-8"))
    laws = data.get("laws", [])
    if not laws:
        return None
    # 完全一致を優先、無ければ最短タイトル（＝本体法令を狙う）
    exact = [l for l in laws if l.get("revision_info", {}).get("law_title") == title]
    pick = exact[0] if exact else min(
        laws, key=lambda l: len(l.get("revision_info", {}).get("law_title", "") or "zzzz"))
    return pick.get("law_info", {}).get("law_id")


def do_egov(t: dict) -> dict:
    law_id = t.get("law_id")
    if not law_id:
        law_id = egov_resolve(t["title"])
        time.sleep(SLEEP)
        if not law_id:
            return {"status": "NOTFOUND", "chars": 0, "src": "e-Gov API",
                    "ref": t.get("title", ""), "note": "API名称検索で0件（告示等でe-Gov未収録の可能性）"}
    raw = fetch(f"{EGOV_API}/law_data/{law_id}", timeout=60)
    j = json.loads(raw.decode("utf-8"))
    (RAW / f"{t['no']:02d}_{t['slug']}.json").write_bytes(raw)
    out: list[str] = []
    tree_to_text(j.get("law_full_text", {}), out)
    text = re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()
    (TEXT / f"{t['no']:02d}_{t['slug']}.txt").write_text(text, encoding="utf-8")
    return {"status": "OK", "chars": len(text), "src": "e-Gov API v2",
            "ref": law_id, "note": j.get("revision_info", {}).get("law_title", "")}


def do_mhlw(t: dict) -> dict:
    html = fetch(t["url"], timeout=60).decode("utf-8", "replace")
    (RAW / f"{t['no']:02d}_{t['slug']}.html").write_text(html, encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True)).strip()
    (TEXT / f"{t['no']:02d}_{t['slug']}.txt").write_text(text, encoding="utf-8")
    return {"status": "OK", "chars": len(text), "src": "MHLW t_doc(HTML)",
            "ref": t["url"].split("dataId=")[-1].split("&")[0], "note": ""}


def do_pdf(t: dict) -> dict:
    blob = fetch(t["url"], timeout=90)
    p = RAW / f"{t['no']:02d}_{t['slug']}.pdf"
    p.write_bytes(blob)
    doc = fitz.open(p)
    try:
        text = "".join(doc[i].get_text() for i in range(doc.page_count))
    finally:
        doc.close()
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    (TEXT / f"{t['no']:02d}_{t['slug']}.txt").write_text(text, encoding="utf-8")
    return {"status": "OK", "chars": len(text), "src": "PDF",
            "ref": t["url"], "note": f"{doc.page_count}p" if False else ""}


def do_meti_hub(t: dict) -> dict:
    html = fetch(t["url"], timeout=60).decode("utf-8", "replace")
    (RAW / f"{t['no']:02d}_{t['slug']}.html").write_text(html, encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.lower().endswith(".pdf"):
            links.append(urllib.parse.urljoin(t["url"], href) + "\t" + a.get_text(strip=True))
    body = "リンク集ページ（参照用）。掲載PDFリンク:\n" + "\n".join(links)
    (TEXT / f"{t['no']:02d}_{t['slug']}.txt").write_text(body, encoding="utf-8")
    return {"status": "OK", "chars": len(links), "src": "METI hub(links)",
            "ref": t["url"], "note": f"{len(links)} PDFリンク抽出"}


HANDLERS = {"egov": do_egov, "mhlw": do_mhlw, "pdf": do_pdf, "meti_hub": do_meti_hub}


def main() -> None:
    for d in (RAW, TEXT):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    log(f"=== ボイラ公開法令スクレイピング開始 ({len(TARGETS)}件) ===")
    for t in TARGETS:
        log(f"[{t['no']:02d}] {t['name']} ({t['kind']})")
        try:
            res = HANDLERS[t["kind"]](t)
        except Exception as e:  # noqa
            res = {"status": "ERROR", "chars": 0, "src": t["kind"],
                   "ref": t.get("url", t.get("title", "")), "note": f"{type(e).__name__}: {e}"}
            log(f"    ERROR {e}")
        unit = "links" if t["kind"] == "meti_hub" else "字"
        log(f"    -> {res['status']} {res['chars']}{unit}  {res.get('note','')}")
        rows.append({
            "No": t["no"], "名称": t["name"], "区分": t["kind"],
            "source": res["src"], "参照": res["ref"], "取得日時": now,
            "文字数": res["chars"], "status": res["status"], "備考": res.get("note", ""),
        })
        time.sleep(SLEEP)

    # 台帳TSV
    cols = ["No", "名称", "区分", "source", "参照", "取得日時", "文字数", "status", "備考"]
    with open(CATALOG, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    LOG.write_text("\n".join(log_lines), encoding="utf-8")

    ok = [r for r in rows if r["status"] == "OK" and r["区分"] != "meti_hub"]
    total_chars = sum(r["文字数"] for r in ok)
    log("\n=== 完了 ===")
    log(f"成功 {len(ok)} / 全{len(rows)}件、本文合計 約{total_chars:,}字")
    for r in rows:
        if r["status"] != "OK":
            log(f"  !! {r['No']:>2} {r['名称']}: {r['status']} {r['備考']}")
    log(f"出力: {OUT}")
    LOG.write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
