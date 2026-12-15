#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""点検が効くことの試験 (2026-11-21)。台帳や本文をわざと壊し、点検が不合格にすることを確かめる。

  python3 scripts/dummy/test_dummy.py [本文のディレクトリの名前]     # 台帳の点検の試験 + (合格している本文があれば) 本文の点検の試験
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_check import check_doc  # noqa: E402
from ledger import ROOT, Ledger  # noqa: E402

SRC = ROOT / "data/dummy_main"
DOCS_DIR = sys.argv[1] if len(sys.argv) > 1 else "docs"      # 本文のディレクトリの名前 (例: docs_haiku55_v2)
results = []


def broken_ledger(edit) -> list[str]:
    """台帳の写しを edit(文字列) で書き換えて点検し、不合格の理由の並びを返す"""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copy(SRC / "world.yaml", td / "world.yaml"); (td / "ledger").mkdir()
        for f in (SRC / "ledger").glob("*.yaml"):
            t = f.read_text(encoding="utf-8")
            (td / "ledger" / f.name).write_text(edit(t), encoding="utf-8")
        E, _, _ = Ledger(td).check()
        return [m for _, _, m in E]


def expect(name: str, errors: list[str], needle: str):
    ok = any(needle in e for e in errors)
    results.append(ok)
    print(f"  [{'ok' if ok else 'NG'}] {name}" + ("" if ok else f"  ← 「{needle}」が出ない: {errors[:3]}"))


def sub(old: str, new: str):
    def f(t: str) -> str:
        if old in t:
            assert t.count(old) == 1, f"置き換える文字列が 1 か所でない: {old}"
            return t.replace(old, new)
        return t
    return f


def ledger_tests():
    print("== 台帳の点検の試験")
    expect("壊していない台帳は合格", ["合格"] if not broken_ledger(lambda t: t) else [], "合格")
    expect("参照の循環", broken_ledger(sub(
        '{id: G001-01, type: value, subject: この規定を適用する常用上限圧の範囲, value: "17.6 MPa 以下", must: [常用上限圧]}',
        '{id: G001-01, type: ref, subject: この規定を適用する常用上限圧の範囲, to: "SDB-P101#1", to_fact: P101-01}')), "循環")
    expect("参照の先の項が無い", broken_ledger(sub('to: "SDB-G001#5.3", to_fact: G001-11}\nrevisions:\n  - {rev: A, date: 2013.03.13',
                                              'to: "SDB-G001#9", to_fact: G001-11}\nrevisions:\n  - {rev: A, date: 2013.03.13')), "参照の先の項が無い")
    expect("参照の先の文書が無い", broken_ledger(sub('to: "SDB-W301#3", to_fact: W301-02}', 'to: "SDB-W999#3", to_fact: W301-02}')), "参照の先の文書が台帳に無い")
    expect("たどる先の事実と項の食い違い", broken_ledger(sub('to: "SDB-T501#5", to_fact: T501-08}', 'to: "SDB-T501#4", to_fact: T501-08}')), "参照の先")
    expect("2 回たどった先が、値を書かない事項", broken_ledger(sub('to: "SDB-T501#5", to_fact: T501-08}', 'to: "SDB-T501#5", to_fact: T501-09}')), "値を書かない事項で終わる")
    expect("連鎖の途中を壊す (S701 → P102 → 無い事実)", broken_ledger(sub(
        '{id: P102-01, type: ref, subject: 算定に用いる設計圧力, to: "SDB-P101#3.1", to_fact: P101-02}',
        '{id: P102-01, type: ref, subject: 算定に用いる設計圧力, to: "SDB-P101#3.1", to_fact: P101-99}')), "台帳に無い")
    expect("共通の規定からの上書き", broken_ledger(sub(
        '{id: K601-04, type: value, subject: 張圧試験に用いる水の温度, value: "12 ℃ 以上", must: [水の温度]}',
        '{id: K601-04, type: override, of: G001-09, subject: 張圧試験に用いる水の温度, value: "12 ℃ 以上", must: [水の温度]}')), "系列別の規定からだけ")
    expect("同じ事実を同じ系列で 2 か所から上書き", broken_ledger(sub(
        '{id: S701-06, type: value, subject: 落水管の本数, value: "4 本以上", must: [落水管]}',
        '{id: S701-06, type: override, of: G001-09, subject: 落水管の本数, value: "4 本以上", must: [落水管]}')), "2 か所から上書き")
    expect("改正の後の値が今の値と合わない", broken_ledger(sub('value: "1.3 mm", must: [胴, 食い代]}', 'value: "1.4 mm", must: [胴, 食い代]}')), "今の値")
    expect("改正記号の並び", broken_ledger(sub("  - {rev: B, date: 2021.10.06, fact: P102-05", "  - {rev: C, date: 2021.10.06, fact: P102-05")), "改正記号")
    expect("同じ主語の値が 2 つの文書にある", broken_ledger(sub("subject: 汽室胴の内径の標準", "subject: 束ね管の最小厚さ")), "同じ主語")
    expect("書かないと決めた事項に値", broken_ledger(sub("subject: 自然循環式のボイラの回り比,", "subject: BT 系列の起動時の昇温率,")), "書かないと決めた事項")
    expect("委ねる先が世界の設定に無い", broken_ledger(sub("subject: 開先の形状の細目, external: 溶接施工要領書}", "subject: 開先の形状の細目, external: 溶接の手引き}")), "委ねる先")


def doc_tests():
    L = Ledger(SRC)
    texts = {p.stem: p.read_text(encoding="utf-8") for p in (SRC / DOCS_DIR).glob("*.md")}
    good = [d for d in sorted(L.docs) if d in texts and not check_doc(L, d, texts[d], texts)]
    print(f"== 本文の点検の試験 (合格している本文 {len(good)} 本を壊して確かめる)")
    if not good:
        print("  合格している本文が無いので、試験できない"); results.append(False); return

    def pick(pred):
        return next((d for d in good if pred(d)), None)

    def run(name, doc, edit, needle, others=None):
        if doc is None:
            print(f"  [--] {name}: 当てはまる文書が無い"); return
        t2 = edit(texts[doc])
        if t2 == texts[doc]:
            print(f"  [--] {name}: 書き換える所が見つからない ({doc})"); return
        expect(f"{name} ({doc})", check_doc(L, doc, t2, others or texts), needle)

    vdoc = pick(lambda d: any(f["doc"] == d and f["type"] == "value" and re.search(r"\d", f["value"]) and not f.get("table") for f in L.facts.values()))
    f = next(f for f in L.facts.values() if f["doc"] == vdoc and f["type"] == "value" and re.search(r"\d", f["value"]) and not f.get("table"))
    num = re.search(r"\d+(?:[.,]\d+)*", f["value"]).group(0)
    run("値を書き換える", vdoc, lambda t: t.replace(num, num + "9"), "の値")
    run("台帳に無い数値を足す", vdoc, lambda t: re.sub(r"(## 1\.[^\n]*\n)", r"\1\nなお、点検の間隔は 77 mm とする。\n", t, count=1), "台帳に無い数値")
    run("台帳に無い文書番号を足す", vdoc, lambda t: re.sub(r"(## 1\.[^\n]*\n)", r"\1\n詳しくは SDB-K999 による。\n", t, count=1), "台帳に無い文書番号")
    run("項を 1 つ消す", vdoc, lambda t: re.sub(r"\n## 2\.[^\n]*\n", "\n", t, count=1), "項の見出し")
    run("使わない語", vdoc, lambda t: t + "\nこれはサンプルである。\n", "使わない語")
    run("台帳に無い定めの文を足す", vdoc, lambda t: re.sub(r"(## 1\.[^\n]*\n)", r"\1\n設計者は、図面の照合を毎回行わなければならない。\n", t, count=1), "台帳に無い定めの文")
    L2 = [x["abbr"] for x in L.world["departments"]]
    sec1 = " ".join(str(f.get("value", "")) + f.get("subject", "") for f in L.facts.values() if f["doc"] == vdoc and f["sec"] == "1")
    other = next((x for x in L2 if x not in sec1), None)
    if other:
        run("台帳に無い部門の割り当てを足す", vdoc, lambda t: re.sub(r"(## 1\.[^\n]*\n)", rf"\1\nこの確認は{other}が行う。\n", t, count=1), "台帳に無い部門")
    rdoc = pick(lambda d: any(f["doc"] == d and f["type"] == "ref" for f in L.facts.values()))
    if rdoc:
        rf = next(f for f in L.facts.values() if f["doc"] == rdoc and f["type"] == "ref")
        tdoc, tsec = rf["to"].split("#")
        run("参照の文を消す", rdoc, lambda t: re.sub(re.escape(tdoc) + r"\s*の\s*" + re.escape(tsec), tdoc + " の定め", t), "参照の文")
        val = L.resolve(rf["id"]).get("value", "")
        run("参照の先の値を写す", rdoc, lambda t: re.sub(r"(## 1\.[^\n]*\n)", rf"\1\nなお、その値は {val} である。\n", t, count=1), "台帳に無い数値" if not re.search(r"\d", val) else "写している")
        if tdoc in texts:
            others = dict(texts); others[tdoc] = re.sub(rf"\n#{{2,4}}\s*{re.escape(tsec)}[.．]?\s[^\n]*\n", "\n", texts[tdoc], count=1)
            run("参照の先の文書から項が消えたら、参照している側も不合格", rdoc, lambda t: t + " ", "先の文書の側の問題", others)
    hdoc = pick(lambda d: any("from" in r for r in L.docs[d]["revisions"]))
    if hdoc:
        r = next(r for r in L.docs[hdoc]["revisions"] if "from" in r)
        run("改正来歴の前の値を消す", hdoc, lambda t: t.replace(r["from"], "前の値"), "改める前の値")


if __name__ == "__main__":
    ledger_tests()
    doc_tests()
    print(f"== 試験 {sum(results)} / {len(results)} 件が通った")
    sys.exit(0 if all(results) else 1)
