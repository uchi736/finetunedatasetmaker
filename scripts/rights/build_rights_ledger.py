# -*- coding: utf-8 -*-
"""学習コーパスの文書ごとの権利と利用条件の台帳を作る (2026-11-14)。

出力: data/rights/rights_by_doc.tsv (1 行 1 文書。コーパスの doc 欄で引く)
区分:
  public       著作権法 13 条により権利の目的とならない (法令・告示・訓令・通達)。
               掲載サイトの規約は公共データ利用規約 (第 1.0 版)。利用時は出典を記載する
  own          自社の著作物。社内の利用は自社の判断。社外に出す場合は知財・広報部門の確認
  third_party  第三者の著作物。著作権法 30 条の 4 (情報解析) の範囲で使える可能性があるが、
               掲載サイトの利用条件に営利目的とその準備の禁止があるので、使う前に法務の判断が要る

使い方: python3 scripts/rights/build_rights_ledger.py
corpus_v3 に含まれる doc が台帳に全部あるかは scripts/build_corpus_v3.py が確かめる。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "augment"))
import guards  # noqa: E402

OUT = ROOT / "data" / "rights" / "rights_by_doc.tsv"
RAW = ROOT / "data" / "input" / "boiler_regulations" / "raw"
TECH_LIB = ROOT / "data" / "input" / "review_library"

EGOV = "https://laws.e-gov.go.jp/law/"
MHLW = "https://www.mhlw.go.jp/web/t_doc?dataType=0&pageNo=1&dataId="
METI_T = "https://www.meti.go.jp/policy/tsutatsutou/tuuti1/"
WAYBACK = "経済産業省の掲載ページの保存版 (Wayback Machine) から取得。取得元 URL の記録なし"

PUBLIC_RIGHTS = "著作権法 13 条により権利の目的とならない (法令・告示・訓令・通達)"
PDL = "公共データ利用規約 (第 1.0 版)。出典の記載が条件、商用利用可"
EGOV_SITE = "e-Gov 法令検索: 公共データ利用規約 (第 1.0 版) (6 月の調査表の記載。規約ページは JavaScript で本文を未確認)"
KHK_NOTE = ("経済産業省の掲載 PDF は高圧ガス保安協会の刊行物 (例示基準集) を写したもの。通達本文は 13 条で自由だが、"
            "協会が付けた表紙・編集には協会の権利があり得るので、表紙の行は落とした (clean_ocr_markdown.py)。"
            "掲載は 2003 年頃のバージョンで現行より古い")

# 法令・告示・通達: doc → (種別, 発行元, 取得元, 備考)
REG = {
    "01_anewho": ("法律", "国 (厚生労働省所管)", EGOV + "347AC0000000057", "関係する条だけ抜き出し"),
    "02_boiler_anzen": ("省令", "厚生労働省", EGOV + "347M50002000033", ""),
    "03_boiler_kouzou": ("告示", "厚生労働省", MHLW + "74aa4863", ""),
    "04_atsuyoki_kouzou": ("告示", "厚生労働省", MHLW + "74aa4862", ""),
    "05_kogata_boiler_kouzou": ("告示", "厚生労働省", MHLW + "74058000", ""),
    "06_kani_boiler_kouzou": ("告示", "厚生労働省", MHLW + "74065000", "11/13 追加"),
    "07_tsutatsu_0430004": ("通達", "厚生労働省", "http://www.joshrc.org/files/20030430-004.pdf",
                            "11/13 追加。民間団体のサイトに掲載された通達の写し (画像の PDF を文字起こし)"),
    "08_kagi_shorei": ("省令", "経済産業省", EGOV + "409M50000400051", ""),
    "09_kagi_kaishaku_240315": ("内規 (解釈)", "経済産業省", WAYBACK, ""),
    "11_ippan_kisoku": ("省令", "経済産業省", EGOV + "341M50000400053", "関係する条だけ抜き出し"),
    "11_kouatsu_gas_ho": ("法律", "国 (経済産業省所管)", EGOV + "326AC0000000204", "関係する条だけ抜き出し"),
    "12_kagi_saimoku_kokuji": ("告示", "経済産業省",
                               "https://www.meti.go.jp/policy/safety_security/industrial_safety/law/files/230310kagisaimokukokuji.pdf",
                               "11/13 追加"),
    "13a_ippan_kinousei_kijun": ("通達 (例示基準)", "経済産業省", METI_T + "TS1-1.pdf", "11/13 追加 (文字起こし)。" + KHK_NOTE),
    "13b_tokutei_setsubi_kinousei_kijun": ("通達 (例示基準)", "経済産業省", METI_T + "TS6-1.pdf",
                                           "11/13 追加 (文字起こし)。" + KHK_NOTE),
    "13d_kouatsu_unyou_kaishaku": ("内規 (運用及び解釈)", "経済産業省", METI_T + "aa731.pdf", "11/13 追加"),
    "14_youki_hoan": ("省令", "経済産業省", EGOV + "341M50000400050", ""),
    "15_taiki_ho": ("法律", "国 (環境省所管)", EGOV + "343AC0000000097", "関係する条だけ抜き出し"),
    "15_taiki_kisoku": ("省令", "環境省", EGOV + "346M50000500001", "関係する条だけ抜き出し"),
    "33_denji_kisoku": ("省令", "経済産業省", EGOV + "407M50000400077", "関係する条だけ抜き出し"),
    "34_yousetu_kaisyaku": ("内規 (解釈)", "経済産業省", WAYBACK, ""),
    "35_heiyou_boiler": ("通達", "通商産業省 (現 経済産業省)", WAYBACK, "11/13 追加。手書きの 2 ページを目で読んで書き起こした"),
    "41_anewho_seirei": ("政令", "国 (厚生労働省所管)", EGOV + "347CO0000000318", "関係する条だけ抜き出し"),
    "42_anewho_kisoku": ("省令", "厚生労働省", EGOV + "347M50002000032", "関係する条だけ抜き出し"),
    "43_kouatsu_seirei": ("政令", "国 (経済産業省所管)", EGOV + "409CO0000000020", "関係する条だけ抜き出し"),
    "44_taiki_seirei": ("政令", "国 (環境省所管)", EGOV + "343CO0000000329", "関係する条だけ抜き出し"),
    "45_tokutei_setsubi": ("省令", "経済産業省", EGOV + "351M50000400004", ""),
    "46_kikai_kentei": ("省令", "厚生労働省", EGOV + "347M50002000045", "関係する条だけ抜き出し"),
}
for i in range(1, 8):
    REG[f"13b_tokutei_setsubi_betten{i}"] = ("通達 (例示基準の別添)", "経済産業省", METI_T + f"TS6-{i + 1}.pdf",
                                            "11/13 追加 (文字起こし)。" + KHK_NOTE)

OWN_RIGHTS = "自社の著作物"
OWN_SITE = ("自社サイトのご利用について: 私的使用その他著作権法上認められる範囲を超える複製・公衆送信・改変等は当社の事前の許可が要る。"
            "禁止行為に「営業行為もしくは営利を目的とする行為又はその準備を目的とする行為」がある (外部の閲覧者向けの条件)")
OWN_TRAIN = "社内の検証・社内利用は自社の判断で可 (6 月の調査表: 社内利用は可)"
OWN_EXT = "学習済みモデルやデータを社外に出す・クラウドで学習する場合は知財・広報部門の確認が要る (6 月の調査表)"


# 第三者の技報 (2026-11-14 ユーザーの決定で、個人の検証に限って入れる)
THIRD = {
    "mhi": ("三菱重工技報", "三菱重工業株式会社",
            "三菱重工サイトのご利用条件: 個人の私的使用その他著作権法が認める範囲を超える使用 (複製・改変・配布など) は事前の許可が要る。"
            "禁止事項に「営業活動もしくは営利を目的とする行為、またはその準備を目的とする行為」。robots.txt は検索結果のページだけを禁止 "
            "(控え: terms_20261114/mhi_conditions.txt)"),
    "hitachi": ("日立評論", "株式会社日立製作所",
                "日立のサイトの利用条件: 私的使用など著作権法が明示的に認める場合を除き、事前の許諾なく複製・ダウンロード・公衆送信などはできない。"
                "hitachihyoron.com に robots.txt は無い (調査 external_sources_survey_20261113/summary.md)"),
}
THIRD_TRAIN = ("個人の検証に限って入れる (2026-11-14 ユーザーの決定)。法務部門の確認は取っていない。"
               "業務での利用・本番のモデルの学習には使わない")
THIRD_EXT = "不可。このデータと、これを学習したモデル・その出力を、社外にも業務にも出さない"


def third_downloads(dirname: str) -> dict:
    """取得の記録 (_download.tsv: ファイル名・巻号・発行年・区分・題・URL・取得日) を doc 名で引けるようにする。"""
    f = ROOT / "data" / "input" / "third_party" / dirname / "_download.tsv"
    out = {}
    if f.exists():
        for line in open(f, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) >= 7:
                out[Path(c[0]).stem] = c
    return out


def mtime(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d") if p.exists() else ""


def tech_urls() -> dict:
    """技報の doc (v47n1_02_…) → (PDF の URL, 巻号, 元の題)。分類表とマニフェストから引く。"""
    import openpyxl
    by_hash = {}
    for iss in json.load(open(TECH_LIB / "manifest.json", encoding="utf-8"))["issues"]:
        for p in iss["pdfs"]:
            by_hash[Path(p["url"]).name] = p["url"]
    ws = openpyxl.load_workbook(ROOT / "data/output/pdf_domains.xlsx", read_only=True, data_only=True)["一覧"]
    out = {}
    for vol, no, year, fn, title, *_ in list(ws.iter_rows(values_only=True))[1:]:
        key = f"v{vol}n{no}_{fn[:2]}_"
        out[key] = (by_hash.get(fn[3:], ""), f"第{vol}巻第{no}号 ({year})", title, TECH_LIB / f"vol{vol}_no{no}" / fn)
    return out


def main():
    corpus_dir = ROOT / "data/output/domain_cpt_corpus"
    docs = {}
    for f in ["corpus_v2.jsonl", "corpus_v2_add_gihou.jsonl", "corpus_v2_add_regulation.jsonl",
              "corpus_v2_add_regulation_ocr.jsonl",
              # 2026-11-14 ユーザーの決定「個人の検証なので全部含める」で足した分 (無いファイルは飛ばす)
              "corpus_v2_add_gihou_rest.jsonl", "corpus_v2_add_gihou_nonarticle.jsonl",
              "corpus_v2_add_third_mhi.jsonl", "corpus_v2_add_third_hitachi.jsonl"]:
        if not (corpus_dir / f).exists():
            continue
        for line in open(corpus_dir / f, encoding="utf-8"):
            r = json.loads(line)
            docs.setdefault(r["doc"], set()).add(f)

    tech = tech_urls()
    third = {who: third_downloads(d) for who, d in (("mhi", "mhi_review"), ("hitachi", "hitachi_hyoron"))}
    rows = []
    for doc in sorted(docs):
        files = " ".join(sorted(docs[doc]))
        if doc in REG:
            kind, issuer, url, note = REG[doc]
            src = next((p for p in RAW.glob(doc.split("_")[0] + "_*")), None)
            site = EGOV_SITE if url.startswith(EGOV) else (PDL if "go.jp" in url or url == WAYBACK else
                                                           "民間団体のサイト。本文は通達なので 13 条により自由")
            rows.append(dict(doc=doc, 名称=guards.title_for({"doc": doc}), 種別=kind, 権利者=issuer + " (権利の目的とならない)",
                             取得元=url, 取得日=mtime(src) if src else "", 区分="public", 著作権=PUBLIC_RIGHTS,
                             サイトの利用条件=site, 学習への利用="可", 社外提供="可 (出典を記載する)", 備考=note, 収録=files))
        elif re.match(r"^v\d+n\d+_\d+_", doc):
            key = re.match(r"^v\d+n\d+_\d+_", doc).group(0)
            url, issue, title, pdf = tech.get(key, ("", "", "", Path("")))
            if not url:
                raise SystemExit(f"技報の URL が引けない: {doc}")
            rows.append(dict(doc=doc, 名称=f"自社技報 {issue} {title}", 種別="技報", 権利者="自社", 取得元=url,
                             取得日=mtime(pdf), 区分="own", 著作権=OWN_RIGHTS, サイトの利用条件=OWN_SITE,
                             学習への利用=OWN_TRAIN, 社外提供=OWN_EXT, 備考="", 収録=files))
        elif doc.startswith(("mhi_", "hitachi_")):
            who = "mhi" if doc.startswith("mhi_") else "hitachi"
            got = third[who].get(doc)
            if not got:
                raise SystemExit(f"取得の記録が無い第三者の文書: {doc}")
            name, owner, site = THIRD[who]
            rows.append(dict(doc=doc, 名称=f"{name} {got[1]} {got[4]}", 種別="技報 (第三者)", 権利者=owner, 取得元=got[5],
                             取得日=got[6], 区分="third_party", 著作権=f"{owner}の著作物", サイトの利用条件=site,
                             学習への利用=THIRD_TRAIN, 社外提供=THIRD_EXT, 備考="", 収録=files))
        else:
            raise SystemExit(f"台帳に区分の無い文書: {doc}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"{len(rows)} 文書 → {OUT}  区分 {dict(Counter(r['区分'] for r in rows))}")


if __name__ == "__main__":
    main()
