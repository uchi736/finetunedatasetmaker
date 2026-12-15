#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成した本文を、事実の台帳と機械的に突き合わせる (2026-11-21)。LLM は使わない。

1 本の文書について見ること:
  構成     … 表題、表紙の表 (文書番号・改正記号・日付)、項の見出しが台帳どおりの番号と順であるか、改正来歴
  事実     … 台帳の値が、決めた項に、主語の語と同じ行で書かれているか (表は行ごと)
  参照     … 「<文書> の <項> による」が決めた項にあるか。参照の先の値を、この文書に写していないか
  余計な物 … 台帳に無い「数値 + 単位」、台帳に無い文書番号、使わない語が無いか。字数
  文書の間 … 参照の先の文書の本文に、その項の見出しが実際にあるか (先の文書を書き直したら、こちらも点検し直す)

  python3 scripts/dummy/doc_check.py [--root data/dummy_main] [--docs SDB-G001 ...]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import NUM_UNIT, ROOT, Ledger, norm  # noqa: E402

HEAD = re.compile(r"^(#{2,4})\s*(\d+(?:\.\d+)*)[.．]?\s+(.+?)\s*$")
HIST = re.compile(r"^#{2,4}\s*(?:\d+[.．]?\s*)?改正来歴\s*$")


def has_value(value: str, text_n: str) -> bool:
    """値が本文にあるか。数字で始まる・終わる値は、前後に数字が続かないこと (11 mm が 511 mm に当たらないように)"""
    v = norm(value)
    if not v:
        return False
    pat = (r"(?<![\d.])" if v[0].isdigit() else "") + re.escape(v) + (r"(?![\d])(?!\.\d)" if v[-1].isdigit() else "")
    return re.search(pat, text_n) is not None


def ref_pattern(doc: str, sec: str) -> re.Pattern:
    return re.compile(re.escape(norm(doc)) + r"[A-HJ-NP-Z]?の" + re.escape(sec) + r"(?!\d)(?!\.\d)")


OBLIG = re.compile(r"(なければならない|てはならない|ものとする|必要がある|必要となる|求められる|望ましい|厳禁とする|厳禁である|こと)$")


def unledgered(L: Ledger, doc: str, p: dict) -> list[str]:
    """台帳に無い定めと、台帳に無い部門の割り当てを探す。

    定めの形で終わる文 (〜しなければならない、〜する必要がある など) は、その項の台帳の値・参照の文・委ねる先の名前のどれかを含むか、
    台帳の「書く内容」と 10 字以上重なること。部門の略称は、その項の台帳に出てくるものだけを書いてよい。
    """
    E = []
    d = L.docs[doc]
    depts = [x["abbr"] for x in L.world["departments"]]
    secs = {s["no"]: s for s in d["sections"]}; tables = {t["section"]: t for t in d["tables"]}
    for no, lines in p["sections"].items():
        s = secs.get(no, {}); tb = tables.get(no)
        facts = [f for f in L.facts.values() if f["doc"] == doc and f["sec"] == no]
        anchors, src = [], [s.get("notes", ""), (tb or {}).get("note", ""), (tb or {}).get("caption", "")]
        for f in facts:
            src += [f.get("subject", ""), str(f.get("value", "")), " ".join(f.get("must", []))]
            if f["type"] in ("value", "override"):
                anchors += [norm(c) for c in (f.get("cells") or [f["value"]])]
            elif f["type"] == "restate":
                anchors.append(norm(L.resolve(f["id"]).get("value", "")))
                src.append(str(L.resolve(f["id"]).get("value", "")))        # 再掲の値に入っている部門は、書いてよい
            elif f["type"] == "ref":
                anchors.append(norm(f["to"].split("#")[0]))
            elif f["type"] == "defer":
                anchors += [norm(f["external"]), norm(ext_name(L, doc, f["external"]))]
            if f["type"] == "override":
                anchors.append(norm(L.facts[f["of"]]["doc"]))
        anchors = [x for x in anchors if x]
        notes_n = norm(" ".join(src[:3]))
        src_n = norm(" ".join(src))
        bad_dept = sorted({x for x in depts if norm(x) in norm("\n".join(lines)) and norm(x) not in src_n})
        if bad_dept:
            E.append(f"項 {no} に、台帳に無い部門の割り当てがある: {bad_dept} (台帳のこの項に無い部門を書かない。誰が行うかを作らない)")
        found = []
        for ln in lines:
            if ln.lstrip().startswith("|"):
                continue
            for sent in re.split(r"(?<=。)", ln):
                sn = norm(sent).rstrip("。")
                if not OBLIG.search(sn) or any(x in sn for x in anchors):
                    continue
                if any(sn[i:i + 10] in notes_n for i in range(0, max(1, len(sn) - 9))):
                    continue
                found.append(sent.strip())
        if found:
            E.append(f"項 {no} に、台帳に無い定めの文が {len(found)} つある: " + " / ".join(f"「{x[:60]}」" for x in found[:3])
                     + " (削るか、定めでない説明の文に書き直す。足してよいのは、台帳の定めの理由と用語の説明だけ)")
    return E


def ext_name(L: Ledger, doc: str, name: str) -> str:
    """委ねる先の文書を、本文でどう書くか。略語が決まっていれば略語 (用語集の文書だけは正式な名前)"""
    if doc == L.world.get("glossary_doc"):
        return name
    return next((e["alias"] for e in L.world["external_docs"] if e["name"] == name and e.get("alias")), name)


def plain_terms(L: Ledger, doc: str, lines: list[str]) -> list[str]:
    """社内の用語があるのに、一般の用語で書いている所を探す (用語集の文書は対象外)"""
    if doc == L.world.get("glossary_doc"):
        return []
    body = norm("\n".join(lines))
    pairs = [(g["std"], g["term"]) for g in L.world.get("glossary", [])] + [(e["name"], e["alias"]) for e in L.world["external_docs"] if e.get("alias")]
    return [f"一般の用語「{std}」を書いている。社内の用語「{term}」を使う (言い換えや、括弧での説明を付けない)" for std, term in pairs if norm(std) in body]


def parse(text: str) -> dict:
    """本文を、表題・表紙・項ごとの行・改正来歴に分ける"""
    lines = text.replace("\r", "").split("\n")
    out = dict(title="", cover=[], sections={}, order=[], history=[], titles={})
    cur = "cover"
    for ln in lines:
        if ln.startswith("# ") and not out["title"]:
            out["title"] = ln[2:].strip(); continue
        if HIST.match(ln):
            cur = "history"; continue
        m = HEAD.match(ln)
        if m:
            cur = m.group(2)
            out["order"].append(cur); out["titles"][cur] = m.group(3); out["sections"].setdefault(cur, [])
            continue
        if cur == "cover":
            out["cover"].append(ln)
        elif cur == "history":
            out["history"].append(ln)
        else:
            out["sections"][cur].append(ln)
    return out


def check_doc(L: Ledger, doc: str, text: str, texts: dict[str, str] | None = None) -> list[str]:
    """不合格の理由の並びを返す (空なら合格)。texts = ほかの文書の本文 (文書の間の点検に使う)"""
    E: list[str] = []
    d = L.docs[doc]; w = L.world
    p = parse(text)
    body_lines = [ln for s in p["sections"].values() for ln in s]
    body_n = norm("\n".join(body_lines))
    # --- 構成 ---
    if norm(p["title"]) != norm(d["title"]):
        E.append(f"表題が台帳と違う。1 行目は「# {d['title']}」とする")
    cover_n = norm("\n".join(p["cover"]))
    for label, v in (("文書番号", doc), ("改正記号", d["rev"]), ("改正の日付", d["rev_date"]), ("主管部門", d["owner"])):
        if norm(v) not in cover_n:
            E.append(f"表紙の表に{label}「{v}」が無い")
    want = L.outline(doc)
    got = [n for n in p["order"]]
    if got != [n for n, _ in want]:
        missing = [n for n, _ in want if n not in got]; extra = [n for n in got if n not in dict(want)]
        E.append("項の見出しの番号と順が台帳と違う" + (f"。無い項: {missing}" if missing else "") + (f"。台帳に無い項: {extra}" if extra else "")
                 + ("。順が違う" if not missing and not extra else ""))
    for n, t in want:
        if n in p["titles"] and norm(t) not in norm(p["titles"][n]):
            E.append(f"項 {n} の見出しは「{t}」とする (今は「{p['titles'][n]}」)")
    # --- 事実 ---
    own_values = set()
    for f in L.facts.values():
        if f["doc"] != doc:
            continue
        if f.get("figure"):
            continue                                         # 図の中の値は、図の画像の側で確かめる (gen_figures.py)
        sec_lines = p["sections"].get(f["sec"], [])
        sec_n = norm("\n".join(sec_lines))
        t = f["type"]
        if t in ("value", "override", "restate"):
            cells = f.get("cells") or [f["value"] if t != "restate" else L.resolve(f["id"]).get("value", "")]
            own_values |= {norm(c) for c in cells}
            want_all = cells + list(f.get("must", []))
            if f.get("table"):
                ok = any(ln.lstrip().startswith("|") and all(norm(c) in norm(ln) for c in cells) for ln in sec_lines)
                if not ok:
                    E.append(f"項 {f['sec']} の表に、行「{' | '.join(cells)}」が台帳どおりに無い")
                continue
            if not all(has_value(c, sec_n) for c in cells):
                E.append(f"項 {f['sec']} に、{f['subject']}の値「{cells[0]}」が無い (一字も変えずに書く)")
            elif not any(all(has_value(c, norm(ln)) for c in cells) and all(norm(m) in norm(ln) for m in f.get("must", [])) for ln in sec_lines):
                E.append(f"項 {f['sec']} で、値「{cells[0]}」と同じ文に、{[m for m in f.get('must', [])]} の語が無い ({f['subject']}の値であることが分かるように書く)")
            del want_all
            if f.get("law") and not any(has_value(cells[0], norm(ln)) and norm(f["law"]) in norm(ln) for ln in sec_lines):
                E.append(f"項 {f['sec']} で、値「{cells[0]}」と同じ文に「{f['law']}」が無い ({f['subject']}だけが社内値であり、「{f['law']}」の定めより厳しいことが分かるように、同じ文に書く。法令の側の値は書かない)")
        if t in ("ref", "override"):
            tdoc, tsec = (f["to"].split("#") if t == "ref" else (L.facts[f["of"]]["doc"], L.facts[f["of"]]["sec"]))
            if not ref_pattern(tdoc, tsec).search(sec_n):
                E.append(f"項 {f['sec']} に、参照の文「{tdoc} の {tsec}」が無い ({f['subject']}について、この書き方で指す)")
            if texts is not None and tdoc in texts:
                if tsec not in parse(texts[tdoc])["order"]:
                    E.append(f"参照の先の本文に項が無い: {tdoc} の {tsec} (先の文書の側の問題)")
        if t == "ref":
            r = L.resolve(f["id"])
            if r["kind"] == "value":
                for c in (L.facts[r["home"]].get("cells") or [r["value"]]):
                    toks = {m.group(0) for m in NUM_UNIT.finditer(norm(c))}
                    # この文書の台帳に同じ数値がある場合 (別の事項がたまたま同じ値、表に同じ値を載せている) は、写しと見なさない
                    if toks and has_value(c, body_n) and norm(c) not in own_values and not toks <= L.allowed_numbers(doc):
                        E.append(f"参照の先の値「{c}」を本文に写している ({f['subject']}は「{f['to'].replace('#', ' の ')} による」とだけ書き、値は書かない)")
        if t == "defer" and norm(ext_name(L, doc, f["external"])) not in sec_n:
            E.append(f"項 {f['sec']} に、{f['subject']}は「{ext_name(L, doc, f['external'])}」によることを書く (値は書かない)")
    for i, fg in enumerate(d.get("figures", []), 1):
        if not re.search(rf"図{i}(?!\d)", norm("\n".join(p["sections"].get(fg["section"], [])))):
            E.append(f"項 {fg['section']} に、「図 {i}」を指す文が無い (「図 {i} による」「図 {i} に示す」のように書く。図の中の値は書かない)")
    for tb in d["tables"]:
        sec_n = norm("\n".join(p["sections"].get(tb["section"], [])))
        for r in tb.get("refs", []):
            tdoc, tsec = r.split("#")
            if not ref_pattern(tdoc, tsec).search(sec_n):
                E.append(f"項 {tb['section']} に、参照の文「{tdoc} の {tsec}」が無い")
    E += unledgered(L, doc, p)
    E += plain_terms(L, doc, body_lines + p["history"])
    # --- 余計な物 ---
    allowed = L.allowed_numbers(doc)
    extra = sorted({m.group(0) for m in NUM_UNIT.finditer(body_n)} - allowed)
    if extra:
        E.append(f"台帳に無い数値が本文にある: {extra[:8]} (台帳の値のほかに、単位の付いた数値を書かない)")
    hist_n = norm("\n".join(p["history"]))
    extra_h = sorted({m.group(0) for m in NUM_UNIT.finditer(hist_n)} - L.allowed_numbers(doc, with_history=True))
    if extra_h:
        E.append(f"改正来歴に、台帳に無い数値がある: {extra_h[:8]}")
    pat = re.compile(w["numbering"]["doc_pattern"])
    known = L.doc_refs(doc) | {doc}
    unknown = sorted(set(pat.findall(norm(text))) - known)
    if unknown:
        E.append(f"台帳に無い文書番号を挙げている: {unknown} (挙げてよいのは {sorted(known - {doc})} だけ)")
    bad = [x for x in w.get("forbidden_words", []) if norm(x) in norm(text)]
    if bad:
        E.append(f"使わない語がある: {bad}")
    lo, hi = w.get("doc_chars", [0, 10 ** 9])
    if not lo <= len(text) <= hi:
        E.append(f"字数が {len(text):,} 字 ({lo:,}〜{hi:,} 字にする。事実は増やさず、手順・理由・注意の説明で調える)")
    # --- 改正来歴 ---
    if not p["history"]:
        E.append("「改正来歴」の見出しと中身が無い")
    for r in d["revisions"]:
        row = [ln for ln in p["history"] if norm(r["date"]) in norm(ln) and re.search(rf"(?<![A-Za-z]){r['rev']}(?![A-Za-z])", ln)]
        if not row:
            E.append(f"改正来歴に、{r['rev']} ({r['date']}) の行が無い")
        elif "from" in r and not any(has_value(r["from"], norm(ln)) and has_value(r["to"], norm(ln)) for ln in row):
            E.append(f"改正来歴の {r['rev']} の行に、改める前の値「{r['from']}」と後の値「{r['to']}」を書く")
    return E


def main():
    ap = argparse.ArgumentParser(description="生成した本文の点検")
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
    ap.add_argument("--docs", nargs="*")
    ap.add_argument("--docs-dir", default="docs", help="本文のディレクトリの名前 (--root の下)")
    a = ap.parse_args()
    L = Ledger(Path(a.root))
    texts = {p.stem: p.read_text(encoding="utf-8") for p in (Path(a.root) / a.docs_dir).glob("*.md")}
    ng = 0
    for doc in a.docs or sorted(L.docs):
        if doc not in texts:
            print(f"  [--] {doc}: 本文がまだ無い"); ng += 1; continue
        E = check_doc(L, doc, texts[doc], texts)
        ng += bool(E)
        print(f"  [{'NG' if E else 'ok'}] {doc}: {len(texts[doc]):,} 字" + "".join(f"\n        - {e}" for e in E))
    print(f"== 本文の点検: 不合格 {ng} 本 / {len(a.docs or L.docs)} 本")
    sys.exit(1 if ng else 0)


if __name__ == "__main__":
    main()
