#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の経路が「本当に関係する文書の組」を結んでいるかを、ダミー文書の台帳で測る (2026-12-18)。LLM は使わない。

台帳 (data/dummy_main_v3/ledger) には、文書をまたぐ関係の正解がある:
  ref      … ある項が別の文書の項に値を委ねる (「SDB-G001 の 1 による」)
  override … 系列別の規定が共通の規定の値を上書きする
  restate  … 別の文書の値を再掲する
経路の隣り合う 2 つのチャンクを 1 組とし、その組が台帳の関係で結ばれている割合 (適合) と、
台帳の関係のうち経路のどこかの組で結ばれたものの割合 (再現) を数える。

  文書の単位: 2 つのチャンクの文書の間に、どちら向きでも関係が 1 つ以上ある
  項の単位  : 2 つのチャンクの項 (見出しの番号) の間に関係がある

比べるもの (同じ数の組で):
  無作為    … 文書をまたぐチャンクの組を無作為に選ぶ (下限)
  類似度だけ … 各チャンクから、埋め込みの類似度が最も高い別の文書のチャンクへ (グラフを使わない)
  経路      … sog_graph.py paths の出力 (タグごと)

  python3 scripts/dummy/sog_path_check.py --work data/dummy_main_v3/aug/sog/graph --tags "",_sm,_nosim
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "dummy_main_v3"
sys.path.insert(0, str(ROOT / "scripts" / "augment"))
import holdout as H  # noqa: E402


def held_docs(path, C: list[dict]) -> set[str]:
    """評価用に取り置く文書。除外一覧は組み立て・SoG と同じ holdout.read_doc_list で、コーパスの文書 ID を渡して読む
    (空白や「,」を含む文書 ID も 1 文書として読む)。コーパスの文書と一致しない ID は除外されないので、注意を出す。"""
    docs = {c["doc"] for c in C}
    held, unknown = H.match_docs(H.read_doc_list(path, docs), docs)
    if unknown:
        print(f"注意: 評価用の除外一覧のうち {len(unknown)} 件がコーパスの文書と一致しない (除外されない): "
              f"{'、'.join(unknown[:5])}{' ほか' if len(unknown) > 5 else ''}", file=sys.stderr, flush=True)
    return held


def load_links(root: Path):
    """台帳から、文書の組と項の組の関係を集める。返すのは (文書の組, 項の組, 種類ごとの項の組)。"""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    docs = []
    for f in sorted((root / "ledger").rglob("*.yaml")):
        docs += [d for d in yaml.load_all(open(f, encoding="utf-8"), Loader=loader) if d and "sections" in d]
    fact_at = {}
    for d in docs:
        for s in d["sections"]:
            for fa in s.get("facts", []) or []:
                fact_at[fa["id"]] = (d["doc"], str(s["sec"]))
            for t in s.get("tables", []) or []:
                for row in t.get("rows", []) or []:
                    if isinstance(row, dict) and row.get("id"):
                        fact_at[row["id"]] = (d["doc"], str(s["sec"]))
    sec_pairs: dict[str, set] = collections.defaultdict(set)
    for d in docs:
        for s in d["sections"]:
            a = (d["doc"], top_sec(s["sec"]))
            for fa in s.get("facts", []) or []:
                b = None
                if fa["type"] == "ref" and fa.get("to"):
                    doc, _, sec = str(fa["to"]).partition("#")
                    b = (doc, top_sec(sec or None))
                elif fa["type"] in ("override", "restate") and fa.get("of") in fact_at:
                    b = (fact_at[fa["of"]][0], top_sec(fact_at[fa["of"]][1]))
                if b and b[0] != a[0]:
                    sec_pairs[fa["type"]].add(frozenset([a, b]))
    all_sec = set().union(*sec_pairs.values())
    doc_pairs = {frozenset(x[0] for x in p) for p in all_sec}
    return doc_pairs, all_sec, sec_pairs


def top_sec(sec) -> str | None:
    """項の番号の頭 (「5.3」→「5」)。台帳は細かい番号、チャンクの見出しは頭の番号なので、頭でそろえる。"""
    return str(sec).split(".")[0] if sec not in (None, "") else None


def chunk_sec(c: dict):
    """チャンクの (文書, 項の番号の頭)。見出しの 3 段目の先頭の番号を使う。文書の先頭のチャンク (見出しが 2 段) は
    本文の最初の番号つきの見出し (「1. 適用範囲」) を使う。無ければ None。"""
    parts = (c.get("section") or "").split(" > ")
    if len(parts) >= 3:
        m = re.match(r"\s*(\d+)", parts[2])
        if m:
            return (c["doc"], m.group(1))
    m = re.search(r"^(\d+)\.\s", c.get("text", ""), re.M)
    return (c["doc"], m.group(1) if m else None)


def chunk_secs(c: dict) -> set:
    """チャンクが持つ (文書, 項) の全部。見出しの項に加え、本文の番号つきの見出しの行 (文書の先頭のチャンク)。"""
    out = {chunk_sec(c)}
    out |= {(c["doc"], h) for h in re.findall(r"^(\d+)\.\s", c.get("text", ""), re.M)}
    return out


def score_pairs(pairs, C, doc_pairs, sec_set):
    """組の並び → (文書の単位で関係あり, 項の単位で関係あり, 結ばれた項の組)。"""
    n_doc = n_sec = 0
    hit = set()
    for x, y in pairs:
        dx, dy = C[x]["doc"], C[y]["doc"]
        if frozenset([dx, dy]) in doc_pairs:
            n_doc += 1
        found = [frozenset([sx, sy]) for sx in chunk_secs(C[x]) for sy in chunk_secs(C[y]) if frozenset([sx, sy]) in sec_set]
        if found:
            n_sec += 1
            hit.update(found)
    return n_doc, n_sec, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(D / "aug" / "sog" / "graph"))
    ap.add_argument("--src", default=str(D / "corpus_md_fig.jsonl"))
    ap.add_argument("--tags", default="")
    ap.add_argument("--selected", default="", help="selected_h1.jsonl などの選んだ経路も測る (カンマ区切り)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    C = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    work = Path(a.work)
    held = held_docs(D / "holdout_docs.txt", C)
    ok = [i for i, c in enumerate(C) if c["doc"] not in held]
    doc_pairs, sec_set, by_type = load_links(D)
    docs_ok = {C[i]["doc"] for i in ok}
    sec_set = {p for p in sec_set if all(d in docs_ok for d, _ in p)}
    doc_pairs = {p for p in doc_pairs if all(d in docs_ok for d in p)}
    n_docs = len(docs_ok)
    rows = []
    base_rate = len(doc_pairs) / (n_docs * (n_docs - 1) / 2)

    def add(name, pairs, note=""):
        n_doc, n_sec, hit = score_pairs(pairs, C, doc_pairs, sec_set)
        n = max(1, len(pairs))
        rows.append({"方式": name, "組の数": len(pairs), "文書の単位で関係あり": round(n_doc / n, 4),
                     "項の単位で関係あり": round(n_sec / n, 4), "台帳の項の関係の再現": round(len(hit) / max(1, len(sec_set)), 4),
                     "備考": note})

    # 経路 (タグごと)
    path_pairs = {}
    for tag in a.tags.split(","):
        for hop in (1, 2):
            p = work / f"paths{tag}_h{hop}.jsonl"
            if not p.exists():
                continue
            ps = [json.loads(l) for l in open(p, encoding="utf-8")]
            pairs = [(q["chunks"][k], q["chunks"][k + 1]) for q in ps for k in range(len(q["chunks"]) - 1)]
            path_pairs[(tag, hop)] = pairs
            add(f"経路{tag or '(論文どおり)'} {hop} ホップ", pairs, f"経路 {len(ps):,} 本")
    for sp in filter(None, a.selected.split(",")):
        ps = [json.loads(l) for l in open(work / sp, encoding="utf-8")]
        for typ in ("cot", "cc"):
            q = [x for x in ps if x.get("type") == typ]
            pairs = [(x["chunks"][k], x["chunks"][k + 1]) for x in q for k in range(len(x["chunks"]) - 1)]
            if pairs:
                add(f"選んだ経路 {sp} {typ}", pairs, f"{len(q):,} 本")
    n_ref = len(path_pairs.get(("", 1), [])) or 5000
    rnd = random.Random(a.seed)
    # 無作為 (文書をまたぐ)
    rp = []
    while len(rp) < n_ref:
        x, y = rnd.choice(ok), rnd.choice(ok)
        if C[x]["doc"] != C[y]["doc"]:
            rp.append((x, y))
    add("無作為 (文書をまたぐ)", rp, f"文書の組のうち関係がある割合 {base_rate:.2%}")
    # 類似度だけ (各チャンクの、別の文書で最も近いチャンク)
    E = np.load(work / "emb.npy")
    S = E @ E.T
    docv = np.array([C[i]["doc"] for i in range(len(C))])
    okm = np.zeros(len(C), bool); okm[ok] = True
    sp_pairs = []
    for i in ok:
        m = okm & (docv != docv[i])
        cand = np.flatnonzero(m)
        top = cand[np.argsort(-S[i, cand])[:2]]
        sp_pairs += [(i, int(j)) for j in top]
    add("類似度だけ (別の文書の上位 2)", sp_pairs, "グラフを使わない")
    print(f"台帳の関係: 文書の組 {len(doc_pairs):,} / 項の組 {len(sec_set):,} (種類別 "
          + ", ".join(f"{k} {len(v):,}" for k, v in by_type.items()) + f")、対象の文書 {n_docs}")
    w = max(len(r["方式"]) for r in rows)
    print(f"{'方式':<{w}}  組の数  文書単位  項単位  項の再現  備考")
    for r in rows:
        print(f"{r['方式']:<{w}}  {r['組の数']:>6,}  {r['文書の単位で関係あり']:>7.1%}  {r['項の単位で関係あり']:>6.1%}  "
              f"{r['台帳の項の関係の再現']:>7.1%}  {r['備考']}")
    if a.out:
        json.dump({"links": {"doc_pairs": len(doc_pairs), "sec_pairs": len(sec_set),
                             "by_type": {k: len(v) for k, v in by_type.items()}, "docs": n_docs,
                             "doc_pair_base_rate": base_rate}, "rows": rows},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
