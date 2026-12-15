#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拡張 (SPA) の出力の質を、機械で全数確かめ、読むための抜き取りを作る (2026-11-23)。

機械で見るもの (1 本ごと):
  - 長さ、原文の写しの割合 (12 文字の並びが原文にある割合)
  - 一般の用語 (用語集の std) を、原文に無いのに書いている
  - 社内の用語に、原文に無い言い換えや説明を添えている (「設審 (設計審査会)」「設審とは」)
  - 原文に無い文書番号 (SDB-X000)
  - 上限と下限の取り違え (原文で「以上」の数値を「以下」と書いている、など)
  - 原文の値 (台帳の値) のうち、出力に残っている割合
  - 日本語以外の文字、考えの過程の混入、「この文章」のような原文を指す言い方
チャンクの種類は、図 (図を読んだ文章が入っている)、表 (表の題と表がある)、文章 の 3 つ。

  python3 scripts/dummy/aug_quality.py [--root data/dummy_main_v3] [--aug aug/spa_qwen36.jsonl] [--per-cell 4] [--seed 20261123]
出力: <root>/aug_check/report.json、samples_<種類>.md (読むための抜き取り)、samples_key.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics as st
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "augment"))
import guards  # noqa: E402
from doc_check import has_value  # noqa: E402
from ledger import ROOT, Ledger, norm  # noqa: E402

TYPES = ["key_concepts", "mind_map", "implications", "qa_ct", "case_study", "discussion", "teacher_style"]
TYPE_JA = dict(key_concepts="概念", mind_map="整理", implications="帰結", qa_ct="問答", case_study="設例", discussion="対話", teacher_style="解説")
KINDS = ["文章", "表", "図"]
DOCNO = re.compile(r"SDB-[A-Z]\d{3}")
BOUND = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-zΩμ°%/⁻¹²³0-9]{0,8}?)\s*(以上|以下|未満|を超え)")
META = ("この文章", "上記の文章", "本文章", "原文", "提示され", "与えられた文章", "引用文")
THINK = ("<think", "</think", "Thinking Process", "思考過程")


def shingles(t: str, n: int = 12) -> set[str]:
    t = re.sub(r"\s+", "", unicodedata.normalize("NFKC", t))
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def foreign_chars(t: str) -> str:
    """日本語の文書に出ない文字 (簡体字など JIS に無い漢字、ハングル、キリル文字)"""
    out = []
    for ch in set(t):
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3 or 0x0400 <= o <= 0x04FF:
            out.append(ch)
        elif 0x4E00 <= o <= 0x9FFF:
            try:
                ch.encode("euc_jisx0213")
            except UnicodeEncodeError:
                out.append(ch)
    return "".join(sorted(out))


def bounds(t: str) -> dict[str, set[str]]:
    d = collections.defaultdict(set)
    for m in BOUND.finditer(norm(t).replace(",", "")):
        d[m.group(1)].add(m.group(3))
    return d


def main():
    ap = argparse.ArgumentParser(description="拡張の出力の質を機械で確かめ、読むための抜き取りを作る")
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main_v3"))
    ap.add_argument("--aug", default="aug/spa_qwen36.jsonl")
    ap.add_argument("--per-cell", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--no-samples", action="store_true", help="集計だけをやり直す (読むための抜き取りは作り直さない)")
    ap.add_argument("--out-dir", default="aug_check", help="出力先 (--root からの相対。既定 aug_check)")
    a = ap.parse_args()
    root = Path(a.root); L = Ledger(root); out = root / a.out_dir; out.mkdir(parents=True, exist_ok=True)
    C = [json.loads(l) for l in open(root / "corpus_md_fig.jsonl", encoding="utf-8")]
    M = [json.loads(l) for l in open(root / "corpus_md.jsonl", encoding="utf-8")]
    rows = [json.loads(l) for l in open(root / a.aug, encoding="utf-8")]
    rp = root / (a.aug + ".rejected")
    rej = [json.loads(l) for l in open(rp, encoding="utf-8")] if rp.exists() else []
    gdoc = L.world.get("glossary_doc")
    gloss = L.world.get("glossary", [])
    doc_text = collections.defaultdict(str)
    for c in C:
        doc_text[c["doc"]] += c["text"] + "\n"

    def kind_of(i: int) -> str:
        if C[i]["text"] != M[i]["text"]:
            return "図"
        rows = [l for l in C[i]["text"].splitlines() if l.startswith("|") and not re.search(r"文書番号|改正記号|主管部門|^\| 項目 \| 内容 \|", l)]
        if len(rows) >= (4 if "| 文書番号 |" in C[i]["text"] else 3):       # 表紙の表だけのチャンクは文章に数える (題が太字の表も拾う)
            return "表"
        return "文章"

    kinds = [kind_of(i) for i in range(len(C))]
    src_n = [norm(c["text"]) for c in C]
    src_sh = {}
    # チャンクにある台帳の値 (数字を含む値だけ。その文書の事実で、値がチャンクに書かれているもの)
    by_doc = collections.defaultdict(list)
    for f in L.facts.values():
        if f.get("type") == "value" and f.get("value") and re.search(r"\d", str(f["value"])) and not f.get("cells"):
            by_doc[f["doc"]].append(f)
    chunk_vals = {}

    def vals(i):
        if i not in chunk_vals:
            chunk_vals[i] = [f for f in by_doc[C[i]["doc"]] if has_value(str(f["value"]), src_n[i])]
        return chunk_vals[i]

    per = []                                       # 1 本ごとの記録
    for r in rows:
        i = r["src_idx"]; tpl = r["kind"].replace("spa_", ""); t = r["text"]; tn = norm(t); src = C[i]["text"]
        if i not in src_sh:
            src_sh[i] = shingles(src)
        sh = shingles(t)
        rec = dict(key=r["key"], idx=i, tpl=tpl, kind=kinds[i], doc=r["doc"], n=len(t),
                   copy=round(len(sh & src_sh[i]) / max(1, len(sh)), 3), flags=[])
        if r["doc"] != gdoc:
            std = [g["std"] for g in gloss if norm(g["std"]) in tn and norm(g["std"]) not in src_n[i]]
            if std:
                rec["flags"].append("一般の用語"); rec["std"] = std
            gl = [g["term"] for g in gloss
                  if (re.search(re.escape(g["term"]) + r"\s*[（(][^）)]{2,30}[）)]", t) and not re.search(re.escape(g["term"]) + r"\s*[（(]", src))
                  or (re.search(re.escape(g["term"]) + r"とは", t) and not re.search(re.escape(g["term"]) + r"とは", src))]
            if gl:
                rec["flags"].append("社内の用語に説明を添えた"); rec["gloss"] = gl
        nd = sorted(set(DOCNO.findall(t)) - set(DOCNO.findall(src)) - {r["doc"]})
        if nd:
            rec["flags"].append("原文に無い文書番号"); rec["docno"] = nd
        bs, bo = bounds(src), bounds(t)
        flip = sorted(f"{n} {'/'.join(sorted(d - bs[n]))} (原文は {'/'.join(sorted(bs[n]))})" for n, d in bo.items() if n in bs and d - bs[n])
        if flip:
            rec["flags"].append("上限と下限の取り違えの疑い"); rec["flip"] = flip
        extra = sorted(guards.number_tokens(t) - guards.number_tokens(src + "\n" + r.get("title", "")))
        if extra:
            rec["flags"].append("原文に無い数値"); rec["extra"] = extra
        fc = foreign_chars(t)
        if fc:
            rec["flags"].append("日本語以外の文字"); rec["foreign"] = fc
        if any(w in t for w in THINK):
            rec["flags"].append("考えの過程の混入")
        if any(w in t for w in META):
            rec["flags"].append("原文を指す言い方")
        if r["doc"] not in t:
            rec["flags"].append("文書番号が無い")
        vs = vals(i)
        if vs:
            rec["cover"] = round(sum(has_value(str(f["value"]), tn) for f in vs) / len(vs), 3)
        per.append(rec)

    # ---- 集計 ----
    def agg(recs):
        n = len(recs)
        if not n:
            return dict(n=0)
        fl = collections.Counter(f for r in recs for f in r["flags"])
        cov = [r["cover"] for r in recs if "cover" in r]
        return dict(n=n, chars_median=int(st.median(r["n"] for r in recs)), chars_p10=int(sorted(r["n"] for r in recs)[n // 10]),
                    copy_median=round(st.median(r["copy"] for r in recs), 3), copy_over_half=round(sum(r["copy"] > 0.5 for r in recs) / n, 4),
                    cover_mean=round(st.mean(cov), 3) if cov else None,
                    flags={k: [v, round(v / n, 4)] for k, v in fl.most_common()})

    rej_keys = {}
    for x in rej:
        rej_keys[x["key"]] = x                       # 同じ鍵が 2 度落ちた分は 1 つに数える
    ok_keys = {r["key"] for r in rows}
    rej_final = {k: x for k, x in rej_keys.items() if k not in ok_keys}
    rr = collections.Counter(); rk = collections.Counter(); reason = collections.Counter(); rcell = collections.Counter()
    in_doc = 0
    for k, x in rej_final.items():
        i, tpl, _ = k.split("|"); i = int(i)
        rr[tpl] += 1; rk[kinds[i]] += 1; rcell[(tpl, kinds[i])] += 1; reason[re.sub(r"\(.*", "", x["reason"])] += 1
        if x["reason"] == "原文に無い数値" and x.get("extra"):
            dn = guards.number_tokens(doc_text[C[i]["doc"]])
            in_doc += all(e in dn for e in x["extra"])
    acc_t = collections.Counter(r["tpl"] for r in per); acc_k = collections.Counter(r["kind"] for r in per)
    acc_c = collections.Counter((r["tpl"], r["kind"]) for r in per)
    rep = dict(
        accepted=len(rows), rejected_final=len(rej_final), rejected_then_ok=len(rej_keys) - len(rej_final),
        chunks=dict(total=len(C), by_kind=dict(collections.Counter(kinds)), used=len({r["idx"] for r in per}),
                    used_by_kind=dict(collections.Counter(kinds[i] for i in {r["idx"] for r in per}))),
        reject_reason=dict(reason), reject_numbers_all_in_same_doc=in_doc,
        reject_rate_by_type={t: [rr[t], round(rr[t] / max(1, rr[t] + acc_t[t]), 4)] for t in TYPES},
        reject_rate_by_kind={k: [rk[k], round(rk[k] / max(1, rk[k] + acc_k[k]), 4)] for k in KINDS},
        reject_rate_by_cell={f"{t}|{k}": [rcell[(t, k)], round(rcell[(t, k)] / max(1, rcell[(t, k)] + acc_c[(t, k)]), 4)] for t in TYPES for k in KINDS},
        all=agg(per), by_type={t: agg([r for r in per if r["tpl"] == t]) for t in TYPES},
        by_kind={k: agg([r for r in per if r["kind"] == k]) for k in KINDS},
        types_per_chunk=dict(sorted(collections.Counter(collections.Counter(r["idx"] for r in per).values()).items())),
    )
    json.dump(rep, open(out / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out / "per_item.jsonl", "w", encoding="utf-8") as f:
        for r in per:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if a.no_samples:
        print(json.dumps({k: rep[k] for k in ("chunks", "reject_rate_by_kind", "reject_rate_by_cell")}, ensure_ascii=False)); return
    # ---- 読むための抜き取り: 型 × チャンクの種類ごとに per-cell 本。チャンクは重ならないようにする ----
    rng = random.Random(a.seed); by_key = {r["key"]: r for r in rows}; used = set(); key = {}
    for k in KINDS:
        lines = [f"# 抜き取り: チャンクの種類 = {k}\n"]
        n = 0
        for t in TYPES:
            pool = [r for r in per if r["kind"] == k and r["tpl"] == t and r["idx"] not in used and r["doc"] != gdoc]
            rng.shuffle(pool)
            for r in pool[:a.per_cell]:
                used.add(r["idx"]); n += 1; sid = f"{k}-{n:02d}"; i = r["idx"]
                key[sid] = dict(key=r["key"], doc=r["doc"], tpl=t, flags=r["flags"])
                facts = [f for f in L.facts.values() if f["doc"] == r["doc"] and (
                    (f.get("value") and has_value(str(f["value"]), src_n[i])) or (f.get("type") in ("ref", "override", "defer", "restate") and norm(f["subject"])[:8] in src_n[i]))]
                lines.append(f"\n---\n\n## {sid} (型: {TYPE_JA[t]} / 文書: {r['doc']} {L.docs[r['doc']]['title']})\n")
                lines.append("### 原文のチャンク\n\n" + C[i]["text"].strip() + "\n")
                ctx = guards.context_block(C, i)
                if ctx:
                    lines.append("### 生成のときに添えた前のチャンクの文脈\n\n" + ctx.strip() + "\n")
                lines.append("### 台帳 (このチャンクに関わる事実)\n")
                for f in facts[:40]:
                    extra = "".join(f" {x}={f[x]}" for x in ("to", "to_fact", "law", "series", "defer_to") if f.get(x))
                    lines.append(f"- [{f['id']}] {f.get('type')}: {f['subject']} = {f.get('value', '')}{extra}")
                lines.append("\n### 拡張の出力\n\n" + by_key[r["key"]]["text"].strip() + "\n")
        (out / f"samples_{k}.md").write_text("\n".join(lines), encoding="utf-8")
    json.dump(key, open(out / "samples_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"抜き取り {len(key)} 本 → {out}/samples_*.md")


if __name__ == "__main__":
    main()
