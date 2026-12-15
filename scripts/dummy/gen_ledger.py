#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文書の体系 (data/dummy_main/system.yaml) から、文書ごとの事実の台帳を Claude API に書かせる (2026-11-22)。

1 本の文書について:
  1. 参照する先の文書を選ばせる (先に作った区分の文書と、自分の区分の先頭の文書からだけ選べる。値を決める参照が循環しない)
  2. 選んだ文書の事実の一覧を渡して、台帳を JSON で書かせる
  3. 形の点検と、台帳全体の点検 (ledger.py: 参照を先までたどる、上書き、改正、主語の衝突) に掛ける
  4. 不合格なら、理由を添えて書き直させる (上限 --max-rounds 回)。合格したものだけ ledger/gen/<文書>.yaml に書く

区分ごとに順に進める。区分の中は並列に書かせ、点検と書き込みは 1 本ずつ行う (同時に作った 2 本の主語の衝突を捕まえるため)。
途中で止めても、できた分は残る (もう一度実行すると続きから)。

  ANTHROPIC_API_KEY=... python3 scripts/dummy/gen_ledger.py [--docs SDB-G002 ...] [--category P] [--limit 20] [--budget 5.0] [--workers 4]

モデルは既定 claude-sonnet-5-5 (公式 SDK)。費用は応答の usage から計算して表示し、--budget (ドル) を超えたら新しい文書を始めない。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import sys
import threading
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import NUM_UNIT, ROOT, Ledger, load_raw, norm  # noqa: E402

PRICE = {"claude-sonnet-5-5": dict(inp=2.0, out=10.0, cread=0.10, cwrite=2.5), "claude-opus-5-5": dict(inp=4.0, out=20.0, cread=0.20, cwrite=5.0),
         "claude-haiku-5-5": dict(inp=0.10, out=0.50, cread=0.01, cwrite=0.125)}          # 100 万トークンあたりのドル
FACT_TYPES = ["value", "ref", "override", "restate", "defer"]
S = {"type": "string"}
FACT = {"type": "object", "additionalProperties": False,
        "properties": {"id": S, "type": {"type": "string", "enum": FACT_TYPES}, "subject": S, "value": S, "must": {"type": "array", "items": S},
                       "to": S, "to_fact": S, "of": S, "external": S, "law": S},
        "required": ["id", "type", "subject", "value", "must", "to", "to_fact", "of", "external", "law"]}
FIG_KINDS = ["寸法図", "手順の流れ図", "グラフ", "系統図"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rev", "rev_date", "sections", "tables", "figures", "revisions"],
          "properties": {
              "rev": S, "rev_date": S,
              "sections": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["sec", "title", "notes", "facts"],
                                                      "properties": {"sec": S, "title": S, "notes": S, "facts": {"type": "array", "items": FACT}}}},
              "tables": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                    "required": ["id", "section", "section_title", "caption", "note", "columns", "rows"],
                                                    "properties": {"id": S, "section": S, "section_title": S, "caption": S, "note": S,
                                                                   "columns": {"type": "array", "items": S},
                                                                   "rows": {"type": "array", "items": {"type": "array", "items": S}}}}},
              "figures": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                     "required": ["id", "section", "caption", "kind", "drawing", "items"],
                                                     "properties": {"id": S, "section": S, "caption": S, "kind": {"type": "string", "enum": FIG_KINDS}, "drawing": S,
                                                                    "items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                                                                         "required": ["label", "value"], "properties": {"label": S, "value": S}}}}}},
              "revisions": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["rev", "date", "note", "fact", "from", "to"],
                                                       "properties": {"rev": S, "date": S, "note": S, "fact": S, "from": S, "to": S}}}}}
PICK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["refs"], "properties": {"refs": {"type": "array", "items": S}}}

RULES = """あなたは、ボイラの製造会社 (架空の会社) の設計部門で、社内の設計規定の中身を決める技術者である。
これから 1 本の設計規定について、その規定に書く「事実の台帳」を作る。台帳は、あとで別の書き手が文章にするもとになる一覧である。
台帳の事実は、学習したモデルを試す問いの正解にもなる。だから、1 件ずつが、問いと答えにできる具体的な事実でなければならない。

## 事実の種類 (type)
- value    … この項に値がある。value に値を書く。数値でも、言葉 (部門、会議、様式、方法、扱い) でもよい
- ref      … 値はほかの文書にある。to に「文書番号#項」、to_fact にその事実の id を書く。value は空にする
- override … 系列別の規定だけが使える。共通の規定の事実 (of にその id) の値を、この系列に限って別の値に代える。value に代えた後の値を書く
- restate  … ほかの文書の事実 (of) を、同じ値でもう一度書く。value は空にする
- defer    … 手元に無い文書 (external にその名前) に委ねる。value は空にする
使わない欄は空の文字列 (must は空の並び) にする。

## 中身の決まり
1. 数値は、実在の法令や規格の値に合わせない。もっともらしい範囲で、端数のある特徴的な値にする (例 13.5 mm、432 ℃、0.42、37 分)。切りのよい値 (10、50、100 など) は避ける
2. 上限や下限の値は、value に「以下」「以上」「を超える」「未満」まで書く (例「58 mm 以下」「13.5 mm 以上」)。境目を書き手に考えさせない
3. 言葉の値は短くする (30 字まで)。例: 「ボ耐圧」「設計審査会」「大きい方」「補強する」「発注の前」「様式 P104-1」
4. subject は、その事実が何についてかを、ほかの事実と区別できる名詞の句で書く。同じ subject を、ほかの文書の事実と重ねない
5. must には、subject に含まれる語を 1〜2 語入れる (書き手が、値と同じ文に入れる語)。value、override、restate に付ける。value に含まれる語は must にしない
6. 部門は略称で書く。使ってよい部門、会議、手元に無い文書、法令の名前は、下の「世界の設定」にあるものだけである。新しい部門や会議を作らない
7. 様式を置くときは「様式 <文書の区分と番号>-<連番>」の形にする (例 様式 P104-1)
8. 法令より厳しい社内値には law に法令の名前を書く。法令の側の値は書かない
9. 「書かない事項」に値を置かない。触れるなら defer にする
10. 実在の会社名、実在の製品の型式名を書かない。材料の記号は JIS の一般的な記号 (SB450、STB340 など) を使ってよい
11. 項 (sections) は 5〜8 つ。最初は「適用範囲」、最後は「記録」などにする。項の番号 sec は "1"、"2"、"4.1" のような文字列で、小さい項を置くときは親の項も置く
12. notes には、その項に書く内容の説明を 1〜2 文で書く。notes に数値や部門を書かない (事実は facts に書く)
13. 表 (tables) は、表だけの項を取り、その項は tables の section と section_title にだけ書く (sections には入れない)。表の id は「<文書の区分と番号>-T1」「-T2」。表の 1 列目は行の名前にする。
    数値の基準は、できるだけ表にまとめる (区分ごと、寸法ごと、材料ごとの値など)。表の行も、1 行が 1 つの事実である
18. 図 (figures) は、sections にある項のどれかに付ける (section にその項の番号)。図の id は「<文書の区分と番号>-F1」。kind は 寸法図・手順の流れ図・グラフ・系統図 のどれか。
    caption は図の題。items は、図の中に書き込む値で、label に何の値か、value に値を書く (3〜7 件)。図の中の値は、本文や表に重ねて書かない (図を見ないと分からない事実にする)。
    drawing には、図に何をどう描くかを、絵を描く人に伝わるように 2〜4 文で書く (形、並び、どこにどの値を書き込むか)
19. 社内の用語を使う。下の「世界の設定」の glossary にある一般の用語 (std) は書かず、社内の用語 (term) で書く。手元に無い文書は external に正式な名前を書く
14. id は「<文書の区分と番号>-<2 けたの連番>」(例 P104-01)。項の順に振る
15. 改正 (revisions) は A から順に並べ、I と O は使わない。最初は「新規に制定した。」。値を改めた改正には、fact にその事実の id、from に前の値、to に今の値を書く
    (to は、今の value に含まれる数値と単位。例 value が「13.5 mm 以上」なら to は「13.5 mm」)。値の変更でない改正は、fact・from・to を空にする
16. rev と rev_date は、最後の改正と同じにする。日付は 2023.04.12 の形。新規の制定は 2008〜2018 年、最後の改正は 2019〜2025 年にする
17. 参照 (ref) は、与えられた「参照してよい事実」からだけ選ぶ。to の項と to_fact の事実の項を合わせる。参照の先の値を、こちらの台帳の value に書かない
"""


def to_json_shape(d: dict) -> dict:
    """台帳 (YAML の形) を、モデルに書かせる JSON の形にする (例として見せるため)"""
    def fact(f):
        return {"id": f["id"], "type": f["type"], "subject": f["subject"], "value": str(f.get("value", "")), "must": list(f.get("must", [])),
                "to": f.get("to", ""), "to_fact": f.get("to_fact", ""), "of": f.get("of", ""), "external": f.get("external", ""), "law": f.get("law", "")}
    return {"figures": [{"id": g["id"], "section": str(g["section"]), "caption": g["caption"], "kind": g.get("kind", "寸法図"), "drawing": g.get("drawing", ""),
                         "items": [{"label": i["label"], "value": str(i["value"])} for i in g.get("items", [])]} for g in d.get("figures", [])],
            "rev": d["rev"], "rev_date": d["rev_date"],
            "sections": [{"sec": str(s.get("sec", s.get("no"))), "title": s["title"], "notes": s.get("notes", ""), "facts": [fact(f) for f in s.get("facts", [])]} for s in d["sections"]],
            "tables": [{"id": t["id"], "section": str(t["section"]), "section_title": t["section_title"], "caption": t["caption"], "note": t.get("note", ""),
                        "columns": t["columns"], "rows": t["rows"]} for t in d.get("tables", [])],
            "revisions": [{"rev": r["rev"], "date": r["date"], "note": r["note"], "fact": r.get("fact", ""), "from": r.get("from", ""), "to": r.get("to", "")} for r in d["revisions"]]}


def from_json_shape(j: dict, spec: dict) -> dict:
    """モデルの JSON を台帳 (YAML の形) に直す。表題・主管・区分は体系のものを入れる"""
    d = {"doc": spec["doc"], "title": spec["title"], "rev": j["rev"].strip(), "rev_date": j["rev_date"].strip(), "owner": spec["owner"], "kind": spec["kind"]}
    if spec["kind"] == "series":
        d["series"] = spec["series"]
    d["sections"] = []
    for s in j["sections"]:
        facts = []
        for f in s["facts"]:
            g = {"id": f["id"].strip(), "type": f["type"], "subject": f["subject"].strip()}
            t = f["type"]
            if t in ("value", "override"):
                g["value"] = f["value"].strip()
            if t == "ref":
                g["to"], g["to_fact"] = f["to"].strip(), f["to_fact"].strip()
            if t in ("override", "restate"):
                g["of"] = f["of"].strip()
            if t == "defer":
                g["external"] = f["external"].strip()
            if t in ("value", "override", "restate") and f["must"]:
                must = [m.strip() for m in f["must"] if m.strip() and norm(m) not in norm(f["value"])]      # 値と重なる語は、同じ文にあることの確かめにならないので落とす
                if must:
                    g["must"] = must
            if f["law"].strip() and t in ("value", "override"):
                g["law"] = f["law"].strip()
            facts.append(g)
        if not s["facts"] and s["sec"].strip() in {t["section"].strip() for t in j["tables"]}:
            continue                                         # 表だけの項は tables の側で持つ
        sec = {"sec": s["sec"].strip(), "title": s["title"].strip()}
        if s["notes"].strip():
            sec["notes"] = s["notes"].strip()
        sec["facts"] = facts
        d["sections"].append(sec)
    tabs = []
    for t in j["tables"]:
        tb = {"id": t["id"].strip(), "section": t["section"].strip(), "section_title": t["section_title"].strip(), "caption": t["caption"].strip(),
              "columns": t["columns"], "key_col": 0, "rows": t["rows"]}
        if t["note"].strip():
            tb["note"] = t["note"].strip()
        tabs.append(tb)
    if tabs:
        d["tables"] = tabs
    figs = [{"id": g["id"].strip(), "section": g["section"].strip(), "caption": g["caption"].strip(), "kind": g["kind"], "drawing": g["drawing"].strip(),
             "items": [{"label": i["label"].strip(), "value": i["value"].strip()} for i in g["items"]]} for g in j.get("figures", [])]
    if figs:
        d["figures"] = figs
    # 項の説明 (notes) に「1 本あたり」のような数え方が入ることがある。本文に出てよい数値として登録する
    allow = sorted({m.group(0) for s in d["sections"] for m in NUM_UNIT.finditer(norm(s.get("notes", "")))})
    if allow:
        d["allow"] = allow
    d["revisions"] = []
    for r in j["revisions"]:
        e = {"rev": r["rev"].strip(), "date": r["date"].strip(), "note": r["note"].strip()}
        if r["fact"].strip():
            e.update(fact=r["fact"].strip(), **{"from": r["from"].strip(), "to": r["to"].strip()})
        d["revisions"].append(e)
    return d


def plan(spec: dict) -> dict:
    """文書ごとの作りの割り当て (文書番号から決まる乱数で決める。評価のための仕込みを全体で散らす)"""
    rng = random.Random(int(hashlib.sha256(spec["doc"].encode()).hexdigest()[:8], 16))
    n_rev = rng.choice([1, 2, 2, 3, 3, 4])
    fig_kind = {"G": "手順の流れ図", "K": "手順の流れ図", "E": "系統図", "D": "系統図", "C": "系統図", "A": "系統図", "T": "グラフ", "M": "グラフ"}.get(spec["cat"], "寸法図")
    return dict(n_rev=n_rev, n_change=min(n_rev - 1, rng.choice([0, 1, 1, 2])), n_law=1 if rng.random() < 0.3 else 0, n_table=rng.choice([1, 2, 2, 2, 3]),
                figure=fig_kind if rng.random() < 0.4 else "", n_defer=rng.choice([0, 1, 1, 2]),
                n_override=rng.choice([2, 3, 3, 4]) if spec["kind"] == "series" else 0, restate=spec["kind"] == "series" and rng.random() < 0.4)


def load_system(root: Path) -> tuple[list[dict], dict]:
    sysm = yaml.safe_load(open(root / "system.yaml", encoding="utf-8"))
    specs = []
    for ci, c in enumerate(sysm["categories"]):
        for i, (num, title) in enumerate(sysm["docs"].get(c["letter"], {}).items()):
            num = str(num)
            spec = dict(doc=f"SDB-{c['letter']}{num}", key=f"{c['letter']}{num}", title=title, owner=c["owner"], cat=c["letter"], cat_name=c["name"], cat_order=ci,
                        kind="series" if c["letter"] == "S" else "common")
            if spec["kind"] == "series":
                spec["series"] = {"7": "AQ", "8": "BT", "9": "CW"}[num[0]]
            specs.append(spec)
    return specs, sysm


def fact_index(L: Ledger, doc: str) -> str:
    d = L.docs[doc]
    rows = [f"### {doc} {d['title']} ({'系列別 ' + d.get('series', '') if d.get('kind') == 'series' else '共通'})"]
    for f in L.facts.values():
        if f["doc"] == doc:
            v = f.get("value", "") if f["type"] in ("value", "override") else {"ref": "(ほかの文書を参照)", "defer": "(手元に無い文書に委ねる)", "restate": "(再掲)"}[f["type"]]
            rows.append(f"- {f['id']} | 項 {f['sec']} | {f['type']} | {f['subject']} | {v}")
    return "\n".join(rows)


def validate(d: dict, spec: dict, pl: dict, world: dict, allowed_targets: set[str]) -> list[str]:
    """形の点検。不合格の理由の並びを返す"""
    E = []
    key = spec["key"]
    depts = [x["abbr"] for x in world["departments"]]
    ext = {x["name"] for x in world["external_docs"]}
    facts = [f for s in d["sections"] for f in s["facts"]]
    ids = [f["id"] for f in facts]
    for i in ids:
        if not re.fullmatch(re.escape(key) + r"-\d{2}", i):
            E.append(f"id の形が違う: {i} (「{key}-01」の形にする)")
    if len(set(ids)) != len(ids):
        E.append("id が重複している")
    if not 14 <= len(facts) <= 26:
        E.append(f"項の事実が {len(facts)} 件 (16〜22 件にする)")
    nums = [f for f in facts if f["type"] in ("value", "override") and NUM_UNIT.search(norm(f.get("value", "")))]
    if len(nums) < 4:
        E.append(f"項の事実のうち、単位の付いた数値の値が {len(nums)} 件 (5 件以上にする)")
    words = [f for f in facts if f["type"] == "value" and not re.search(r"\d", f.get("value", ""))]
    if len(words) < 5:
        E.append(f"担当・手順・扱いのような言葉の値が {len(words)} 件 (6 件以上にする)")
    refs = [f for f in facts if f["type"] == "ref"]
    if not 2 <= len(refs) <= 6:
        E.append(f"参照が {len(refs)} 件 (2〜5 件にする)")
    for f in refs:
        if f["to"].split("#")[0] not in allowed_targets:
            E.append(f"{f['id']}: 参照の先 {f['to']} は、与えた文書に無い")
    for f in facts:
        t = f["type"]
        if t in ("value", "override"):
            v = f.get("value", "")
            if not v:
                E.append(f"{f['id']}: value が空")
            if len(v) > 34:
                E.append(f"{f['id']}: value が長い ({len(v)} 字)。30 字までにし、1 つの事実に 1 つの値だけを書く")
            for m in f.get("must", []):
                if norm(m) not in norm(f["subject"]):
                    E.append(f"{f['id']}: must の「{m}」が subject に無い (subject に含まれる語にする)")
            for x in re.findall(r"ボ[^\s、。のがをはにとで及びまたは]{1,2}", v):
                if x not in depts and not any(x.startswith(dp) for dp in depts):
                    E.append(f"{f['id']}: 世界の設定に無い部門らしい語がある: {x}")
            for m in re.findall(r"[^\s、。]{2,8}(?:審査会|委員会|会議)", v):
                if not any(w in m for w in world.get("meetings", [])):
                    E.append(f"{f['id']}: 世界の設定に無い会議: {m} (使えるのは {world.get('meetings')})")
            for m in re.findall(r"様式\s*[A-Za-z0-9\-]+", v):
                if not re.fullmatch(r"様式\s*" + re.escape(key) + r"-\d{1,2}", m):
                    E.append(f"{f['id']}: 様式の番号の形が違う: {m} (「様式 {key}-1」の形にする)")
        if t == "defer" and f.get("external") not in ext:
            E.append(f"{f['id']}: 委ねる先が世界の設定に無い: {f.get('external')} (使えるのは {sorted(ext)})")
        for w in world.get("forbidden_words", []):
            if w in f["subject"] or w in str(f.get("value", "")):
                E.append(f"{f['id']}: 使わない語がある: {w}")
    tsecs = {t["section"] for t in d.get("tables", [])}
    for s in d["sections"]:
        if s["sec"] in tsecs:
            E.append(f"表の項 {s['sec']} が sections にもある (表だけの項にし、sections からは外す)")
    for t in d.get("tables", []):
        if not re.fullmatch(re.escape(key) + r"-T\d", t["id"]):
            E.append(f"表の id の形が違う: {t['id']}")
        if not 3 <= len(t["rows"]) <= 9 or any(len(r) != len(t["columns"]) for r in t["rows"]):
            E.append(f"表 {t['id']} の行が 4〜8 行でない、または列の数が合わない")
    if len(d.get("tables", [])) != pl["n_table"]:
        E.append(f"表が {len(d.get('tables', []))} つ ({pl['n_table']} つにする)")
    figs = d.get("figures", [])
    if bool(figs) != bool(pl["figure"]) or len(figs) > 1:
        E.append("図を 1 つ置く" if pl["figure"] else "図は置かない (figures を空にする)")
    for g in figs:
        if not re.fullmatch(re.escape(key) + r"-F\d", g["id"]):
            E.append(f"図の id の形が違う: {g['id']} (「{key}-F1」にする)")
        if g["section"] not in {s["sec"] for s in d["sections"]}:
            E.append(f"図 {g['id']} の section「{g['section']}」が sections に無い (facts のある項の番号にする)")
        if not 3 <= len(g["items"]) <= 8:
            E.append(f"図 {g['id']} の items が {len(g['items'])} 件 (3〜7 件にする)")
        if len(g["drawing"]) < 30:
            E.append(f"図 {g['id']} の drawing が短い (何をどう描くかを 2〜4 文で書く)")
        txt = norm(" ".join(str(f.get("value", "")) for f in facts) + " ".join(c for t in d.get("tables", []) for r in t["rows"] for c in r))
        for it in g["items"]:
            for m in NUM_UNIT.finditer(norm(it["value"])):
                if m.group(0) in txt:
                    E.append(f"図 {g['id']} の値「{it['value']}」が、項の事実か表にもある (図の中だけの値にする)")
    std = [x["std"] for x in world.get("glossary", [])]
    blob = json.dumps({k: v for k, v in d.items() if k not in ("title", "doc")}, ensure_ascii=False)
    used = sorted({s for s in std if s in re.sub(r'"(external|law)": "[^"]*"', "", blob)})
    if used:
        E.append(f"一般の用語を書いている: {used} (世界の設定の glossary の社内の用語で書く)")
    n_over = sum(f["type"] == "override" for f in facts)
    if spec["kind"] == "series" and n_over < 2:
        E.append(f"上書きが {n_over} 件 (系列別の規定は 2 件以上にする)")
    if spec["kind"] != "series" and (n_over or any(f["type"] == "restate" for f in facts)):
        E.append("共通の規定は override と restate を使えない")
    if len(d["revisions"]) != pl["n_rev"]:
        E.append(f"改正が {len(d['revisions'])} 回 ({pl['n_rev']} 回にする)")
    if sum("fact" in r for r in d["revisions"]) != pl["n_change"]:
        E.append(f"値を改めた改正が {sum('fact' in r for r in d['revisions'])} 件 ({pl['n_change']} 件にする)")
    if sum(bool(f.get("law")) for f in facts) < pl["n_law"]:
        E.append("法令より厳しい社内値 (law を付けた value) を 1 件置く")
    return E


class Stop(Exception):
    pass


class Gen:
    def __init__(self, a):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4)
        self.a = a; self.root = Path(a.root)
        self.specs, self.sysm = load_system(self.root)
        self.raw = load_raw(self.root)                      # 今ある台帳 (読み込んだままの形)
        self.world = yaml.safe_load(open(self.root / "world.yaml", encoding="utf-8"))
        self.lock = threading.Lock()
        self.usage = dict(inp=0, out=0, cread=0, cwrite=0, calls=0)
        self.use_fallback = True
        self.stop = False
        self.L = Ledger(self.root, raw_docs=self.raw)
        self.proto = sorted(self.L.docs)                    # 試作と、前の実行までにできた分
        ex = {d["doc"]: d for d in self.raw}
        self.system_text = (RULES + "\n## 世界の設定\n" + yaml.safe_dump({k: self.world[k] for k in ("company", "departments", "meetings", "series", "numbering", "external_docs", "never_write", "glossary") if k in self.world},
                                                                    allow_unicode=True, sort_keys=False)
                            + "\n## 台帳の例 (共通の規定)\n文書 SDB-P102 胴及び管寄せの最小厚さ算定基準\n" + json.dumps(to_json_shape(ex["SDB-P102"]), ensure_ascii=False)
                            + "\n\n## 台帳の例 (系列別の規定)\n文書 SDB-S701 AQ 系列 設計規定\n" + json.dumps(to_json_shape(ex["SDB-S701"]), ensure_ascii=False) + "\n")

    def cost(self) -> float:
        p = PRICE[self.a.model]; u = self.usage
        return (u["inp"] * p["inp"] + u["out"] * p["out"] + u["cread"] * p["cread"] + u["cwrite"] * p["cwrite"]) / 1e6

    def call(self, system: list, user: str, schema: dict, effort: str, max_tokens: int) -> dict:
        an = self.anthropic
        kw = dict(model=self.a.model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}],
                  output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
        try:
            if self.use_fallback:
                try:        # 拒否されたときに、サーバー側で別のモデルに回す設定 (既定で付ける)
                    r = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
                except an.BadRequestError as e:
                    if "fallback" not in str(e).lower() and "beta" not in str(e).lower():
                        raise
                    print(f"   (拒否時の回し先の設定が使えないので、外して続ける: {str(e)[:120]})", flush=True)
                    self.use_fallback = False
                    r = self.client.messages.create(**kw)
            else:
                r = self.client.messages.create(**kw)
        except an.RateLimitError:
            raise Stop("利用の上限に当たった")
        except an.APIStatusError as e:
            if "credit balance" in str(e).lower() or e.status_code in (401, 403):
                raise Stop(f"API が受け付けない ({e.status_code}): {str(e)[:160]}")
            raise
        u = r.usage
        with self.lock:
            self.usage["inp"] += u.input_tokens; self.usage["out"] += u.output_tokens; self.usage["calls"] += 1
            self.usage["cread"] += getattr(u, "cache_read_input_tokens", 0) or 0; self.usage["cwrite"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        if r.stop_reason == "refusal":
            raise RuntimeError("モデルが応答を断った")
        if r.stop_reason == "max_tokens":
            raise RuntimeError("出力が上限で切れた")
        return json.loads(next(b.text for b in r.content if b.type == "text"))

    def note(self, doc: str, rnd: int, errors: list[str]):
        """不合格の理由を記録に残す (指示文を直す材料にする)"""
        with open(self.root / "ledger_gen_errors.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(doc=doc, round=rnd, errors=errors), ensure_ascii=False) + "\n")

    def eligible(self, spec: dict) -> list[str]:
        """参照してよい文書: 試作 10 本、先に作った区分の文書、自分の区分の先頭の文書 (どれも台帳ができているもの)"""
        order = {c["letter"]: i for i, c in enumerate(self.sysm["categories"])}
        first = {}
        for s in self.specs:
            first.setdefault((s["cat"], s.get("series")), s["doc"])
        out = []
        for doc, d in self.L.docs.items():
            if doc == spec["doc"]:
                continue
            letter = doc[4]
            is_proto = doc in ("SDB-G001", "SDB-P101", "SDB-P102", "SDB-P103", "SDB-M201", "SDB-W301", "SDB-V401", "SDB-T501", "SDB-K601", "SDB-S701")
            if spec["kind"] != "series" and d.get("kind") == "series":
                continue                                           # 共通の規定から、系列別の規定は参照しない
            if is_proto or order[letter] < spec["cat_order"] or doc == first.get((spec["cat"], spec.get("series"))):
                if d.get("kind") == "series" and d.get("series") != spec.get("series"):
                    continue
                out.append(doc)
        return sorted(out)

    def pick(self, spec: dict, elig: list[str]) -> list[str]:
        cat = "\n".join(f"- {d} {self.L.docs[d]['title']}" for d in elig)
        n_c = "うち 2〜3 本は、値を上書きする相手になる共通の規定にする。" if spec["kind"] == "series" else ""
        system = [{"type": "text", "text": "あなたは、ボイラの製造会社の設計部門で、設計規定の体系を管理する技術者である。ある設計規定が、中で参照する (値や手順を引く) ほかの設計規定を選ぶ。"},
                  {"type": "text", "text": "## 参照してよい設計規定の一覧\n" + cat, "cache_control": {"type": "ephemeral"}}]
        user = (f"設計規定「{spec['doc']} {spec['title']}」(区分: {spec['cat_name']}) が参照する設計規定を、一覧から 4〜6 本選んでください。{n_c}"
                "内容のつながりが強いものを選び、SDB-G001 は 1 本に数えて入れてよい。文書番号だけを refs に並べてください。")
        got = self.call(system, user, PICK_SCHEMA, "low", 2000)["refs"]
        refs = [r.strip() for r in got if r.strip() in elig][:6]
        return refs or [d for d in ("SDB-G001",) if d in elig]

    def build(self, spec: dict):
        """1 本の台帳を作る。合格したら書き込み、(文書, 回数, 残った不合格) を返す"""
        pl = plan(spec)
        elig = self.eligible(spec)
        refs = self.pick(spec, elig)
        idx = "\n\n".join(fact_index(self.L, r) for r in refs)
        series = f"、系列 {spec['series']}" if spec["kind"] == "series" else ""
        req = [f"項の事実 (sections の facts) は 16〜22 件。単位の付いた数値の値を 5 件以上、担当・手順・扱い・様式のような言葉の値を 6 件以上入れる",
               "参照 (ref) は 2〜5 件。下の「参照してよい事実」からだけ選ぶ",
               f"手元に無い文書に委ねる事実 (defer) は {pl['n_defer']} 件", f"法令より厳しい社内値 (law) は {pl['n_law']} 件",
               f"表を {pl['n_table']} つ置く (それぞれ 4〜8 行)。数値の基準は表にまとめ、文書の事実の 3 割以上が表の行になるようにする",
               (f"図を 1 つ置く (種類は「{pl['figure']}」が望ましい。図の中に書く値は 3〜7 件)" if pl["figure"] else "図は置かない"),
               f"改正は {pl['n_rev']} 回。そのうち、値を改めた改正は {pl['n_change']} 件"]
        if spec["kind"] == "series":
            req.append(f"上書き (override) は {pl['n_override']} 件。下の事実のうち、共通の規定の、type が value で数値の値を持つものから選ぶ。値は共通の値と変える")
            req.append("再掲 (restate) を 1 件置く" if pl["restate"] else "再掲 (restate) は置かない")
            req.append("この系列に固有の値 (共通の規定に無い事項) を 8 件以上入れる")
        base = (f"次の設計規定の台帳を作ってください。\n\n文書番号: {spec['doc']}\n表題: {spec['title']}\n区分: {spec['cat_name']}{series}\n主管部門: {spec['owner']}\n"
                f"種別: {'系列別の規定 (' + spec['series'] + ' 系列だけに適用する)' if spec['kind'] == 'series' else '共通の規定'}\n\n## この文書の作り\n" + "\n".join(f"- {r}" for r in req)
                + "\n\n## 参照してよい事実 (この一覧にある事実だけを、ref・override・restate の相手にできる)\n" + idx
                + "\n\n表題の範囲に収まる中身にすること。上の「参照してよい事実」にある事項を、同じ subject でもう一度 value として定めないこと (要るなら ref にする)。"
                  "社内の用語 (glossary の term) で書くこと。")
        system = [{"type": "text", "text": self.system_text, "cache_control": {"type": "ephemeral"}}]
        errors, prev = [], None
        for rnd in range(1, self.a.max_rounds + 1):
            user = base if not errors else (base + "\n\n## 前回の台帳の不合格の点\n次の点だけを直し、ほかは変えずに、台帳の全体をもう一度出力してください。\n"
                                            + "\n".join(f"- {e}" for e in errors[:25]) + "\n\n## 前回の台帳\n" + json.dumps(prev, ensure_ascii=False))
            try:
                j = self.call(system, user, SCHEMA, self.a.effort, 16000)
            except RuntimeError as e:
                errors = [str(e)]; continue
            prev = j
            d = from_json_shape(j, spec)
            errors = validate(d, spec, pl, self.world, set(refs))
            if errors:
                self.note(spec["doc"], rnd, errors)
                continue
            with self.lock:                                  # 台帳全体の点検と書き込みは 1 本ずつ
                L2 = Ledger(self.root, raw_docs=self.raw + [d])
                E, _, _ = L2.check()
                errors = [f"{f or doc}: {m}" for doc, f, m in E if doc == spec["doc"] or spec["key"] + "-" in f"{f} {m}"]
                if errors:
                    self.note(spec["doc"], rnd, errors)
                if not errors:
                    out = self.root / "ledger" / "gen"; out.mkdir(parents=True, exist_ok=True)
                    yaml.safe_dump(d, open(out / f"{spec['doc']}.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False, width=1000)
                    self.raw.append(d); self.L = L2
                    return spec["doc"], rnd, [], len([f for f in L2.facts.values() if f["doc"] == spec["doc"]]), refs
        return spec["doc"], self.a.max_rounds, errors, 0, refs

    def run(self):
        a = self.a
        todo = [s for s in self.specs if s["doc"] not in self.L.docs and (not a.docs or s["doc"] in a.docs) and (not a.category or s["cat"] in a.category)]
        if a.limit:
            todo = todo[:a.limit]
        print(f"作る文書 {len(todo)} 本 (今ある台帳 {len(self.L.docs)} 本・事実 {len(self.L.facts):,} 件)。モデル {a.model}、effort {a.effort}", flush=True)
        t0 = time.time(); done, failed = [], {}
        first = {}
        for s in self.specs:
            first.setdefault((s["cat"], s.get("series")), s["doc"])
        groups = []                                          # 区分ごと。その中で、先頭の文書を先に、残りを並列に
        for c in self.sysm["categories"]:
            docs = [s for s in todo if s["cat"] == c["letter"]]
            heads = [s for s in docs if s["doc"] in first.values()]
            rest = [s for s in docs if s["doc"] not in first.values()]
            groups += [g for g in (heads, rest) if g]
        try:
            for g in groups:
                with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
                    futs = {}
                    for s in g:
                        if self.cost() >= a.budget:
                            raise Stop(f"費用が上限 {a.budget} ドルに達した")
                        futs[ex.submit(self.build, s)] = s
                        time.sleep(0.3)
                    for fu in cf.as_completed(futs):
                        s = futs[fu]
                        try:
                            doc, rnd, errs, n, refs = fu.result()
                        except Stop as e:
                            self.stop = True; print(f"   ! 止める: {e}", flush=True); raise
                        except Exception as e:
                            failed[s["doc"]] = [f"{type(e).__name__}: {str(e)[:200]}"]; print(f"   [NG] {s['doc']}: {failed[s['doc']][0]}", flush=True); continue
                        if errs:
                            failed[doc] = errs
                            print(f"   [NG] {doc} {s['title']}: {rnd} 回で合格せず。" + " / ".join(e[:80] for e in errs[:3]), flush=True)
                        else:
                            done.append((doc, rnd, n))
                            print(f"   [ok] {doc} {s['title']}: {rnd} 回目で合格、事実 {n} 件、参照先 {refs}  (累計 {self.cost():.2f} ドル)", flush=True)
        except Stop as e:
            print(f"== 途中で止めた: {e}", flush=True)
        u = self.usage
        rep = dict(model=a.model, effort=a.effort, made=len(done), failed=failed, rounds=dict((d, r) for d, r, _ in done), facts=dict((d, n) for d, _, n in done),
                   usage=u, cost_usd=round(self.cost(), 4), seconds=round(time.time() - t0), docs_total=len(self.L.docs), facts_total=len(self.L.facts),
                   finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        log = self.root / "ledger_gen_log.jsonl"
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rep, ensure_ascii=False) + "\n")
        print(f"== 終わり: 合格 {len(done)} 本・不合格 {len(failed)} 本、台帳は計 {len(self.L.docs)} 本・事実 {len(self.L.facts):,} 件。"
              f"呼び出し {u['calls']} 回、入力 {u['inp']:,}・キャッシュ読み {u['cread']:,}・キャッシュ書き {u['cwrite']:,}・出力 {u['out']:,} トークン、"
              f"{rep['seconds']} 秒、約 {rep['cost_usd']} ドル" + (f" (1 本あたり {rep['cost_usd'] / max(len(done), 1):.3f} ドル)" if done else ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description="文書の体系から、文書ごとの事実の台帳を Claude API に書かせる")
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--docs", nargs="*"); ap.add_argument("--category", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=5.0, help="費用の上限 (ドル)。超えたら新しい文書を始めない")
    Gen(ap.parse_args()).run()


if __name__ == "__main__":
    main()
