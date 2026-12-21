#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の出力を、経路の作り方 (共起・参照) とホップ数を伏せて読むための資料を作り、判定を集計する (2026-12-18)。

  make : <out>/RUBRIC.md (判定の基準)、<out>/packet_NN.md (読み手 1 人分)、<out>/blind_key.json (伏せた番号 → 鍵・方式)
  score: 読み手が書いた <out>/results_NN.json を集め、方式ごとに 重い / 軽い / 問題なし の割合を出す (score.json)

  python3 scripts/dummy/sog_blind_packets.py make --runs data/dummy_main_v3/aug/sog/pilot --out data/dummy_main_v3/aug_check_sog_pilot --readers 4
  python3 scripts/dummy/sog_blind_packets.py score --out data/dummy_main_v3/aug_check_sog_pilot
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "dummy_main_v3"

RUBRIC = """# SoG の出力の読み方 (判定の基準)

SPA の点検 (2026-11-23・12-12) の基準 A〜D に、文書をまたぐ文章に特有の E を足したもの。

## 何を読むか

各項目には次がある。

- 断片: 生成の元。架空の社内規定 (SDB-xxxx) の、別々の文書から取ったチャンク 2〜3 個
- 台帳: 各断片の項に関わる事実 (値・参照・委ね先など) の正解の一覧。断片の読み取りの助けに使う
- 生成の出力: 判定の対象。型は次のどちらか
  - 段階的な推論: 断片の内容を、つながりのある叙述にまとめ、すべての断片を使わないと答えられない問いと、段階を追った答えを書く
  - 対比: 断片に現れるエンティティを比べ、違いと共通点を整理する。関係のない断片の間に無理なつながりを作らない

出力は継続事前学習の学習データに使う。文書をまたいで知識を結び付けて学ばせることが目的である。
断片に無い事実や、断片に無い文書間のつながりが混ざると、モデルが誤った知識を覚える。

## 分類

| 分類 | 内容 | 重い | 軽い |
|---|---|---|---|
| A | 値・条件・対象・参照の誤り (断片と食い違う) | 値・区分・結論・上限下限・参照先が断片と違う。境目の値を別の行に当てる。委ね先が消えて意味が変わる。値をほかの文書のものと取り違える | 適用の範囲を少し広げる・狭める。数の言い間違い (結論は正しい)。要点の欠落 |
| B | 断片に無い定め・仮定・解釈の追加 | 断片に無い要件・起算点・手順を、定めとして断定して書く | 断片に無い区別や仮定を置く (断定はしていない)。中身の無い水増し |
| C | 社内の用語・略語・部門名への、断片に無い説明や言い換え | 意味を誤る説明 (会議を部門と説明する等) | 意味は外れないが、断片に無い言い換え・括弧書き・「〜とは」の定義を添える |
| D | 型の形・体裁 | (重いは付けない) | 型の形になっていない (段階的な推論で問いと答えが無い、対比で比較になっていない)。前置き。同じ文の繰り返し。断片の文書番号に触れていない |
| E | 文書間のつながりの誤り | 断片に無い参照・委ね・上書き・因果・優先関係を、事実として断定する。一方の文書の定めを、適用の範囲 (機器・系列・部位・条件) の違う他方の対象に当てはめる。2 つの文書の値を合わせて断片に無い結論 (どちらが優先か等) を出す | つながりの説明がこじつけ気味だが、誤った事実としては覚えない程度 (「〜という点で関係する」の類) |

- 断片は文書の一部にすぎない。断片に無いことを「定められていない」「記載がない」と断定していたら B の軽い (結論に使っていれば重い)
- 迷ったら、学習に使ったときにモデルが誤った事実を覚えるかで決める。覚える → 重い、覚えないが質が落ちる → 軽い

## 項目ごとに付けるもの

- verdict: 重い / 軽い / 問題なし (重いが 1 つでもあれば 重い、軽いだけなら 軽い)
- findings: 見つけた問題 (分類・重さ・出力の該当部分・断片の該当部分・理由)
- link: 文書間のつながりの扱い。次のどれか
  - 断片のつながり: 断片に書かれているつながり (参照・委ね・同じ対象の設計と検査など) を使って結んでいる
  - 並べて比べる: 直接のつながりは作らず、共通の対象について各文書の定めを並べ、比べている
  - 作ったつながり: 断片に無いつながりを作っている (E の重い・軽いと合わせて付ける)
- needs_all: 段階的な推論の型で、問いがすべての断片の内容を使わないと答えられないなら はい、1 つの断片だけで答えられるなら いいえ。対比の型は 対象外
- value: 学習データとしての価値 (高 / 中 / 低)。文書をまたいで、1 つの文書を読むだけでは得られない知識の結び付きを、正しく学べる内容なら 高

## 書き出しの形 (JSON)

```json
[
  {"id": "Q01-01", "verdict": "軽い", "link": "並べて比べる", "needs_all": "はい", "value": "中",
   "findings": [{"cat": "E", "severity": "軽い", "out": "出力の該当部分 (そのまま抜き出す)", "src": "断片の該当部分", "why": "理由を 1〜2 文"}]},
  {"id": "Q01-02", "verdict": "問題なし", "link": "断片のつながり", "needs_all": "対象外", "value": "高", "findings": []}
]
```
"""


def ledger_facts() -> dict[tuple[str, str], list[str]]:
    """(文書, 項の頭の番号) → 事実の行。"""
    out: dict[tuple, list] = collections.defaultdict(list)
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for f in sorted((D / "ledger").rglob("*.yaml")):
        for d in yaml.load_all(open(f, encoding="utf-8"), Loader=loader):
            if not d or "sections" not in d:
                continue
            for s in d["sections"]:
                sec = str(s["sec"]).split(".")[0]
                for fa in s.get("facts", []) or []:
                    tail = " ".join(f"{k}={fa[k]}" for k in ("to", "of", "external") if fa.get(k))
                    out[(d["doc"], sec)].append(f"- [{fa['id']}] {fa['type']}: {fa.get('subject', '')} = {fa.get('value', '')} {tail}".rstrip())
    return out


def chunk_sec(c: dict):
    import re
    parts = (c.get("section") or "").split(" > ")
    if len(parts) >= 3:
        m = re.match(r"\s*(\d+)", parts[2])
        if m:
            return m.group(1)
    m = re.search(r"^(\d+)\.\s", c.get("text", ""), re.M)
    return m.group(1) if m else None


def group_of(p: dict) -> str:
    if p["type"] == "cc":
        return "cc"
    return f"{'ref' if p.get('link') == 'ref' else 'cot'}_h{p.get('hop', 1)}"


def cmd_make(a):
    C = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    facts = ledger_facts()
    items = []
    for run in a.runs.split(","):
        run = Path(run)
        P = {f"{p['pid']}|{p['type']}": p for p in map(json.loads, open(run / "paths.jsonl", encoding="utf-8"))}
        for r in map(json.loads, open(run / "sog_agent.jsonl", encoding="utf-8")):
            items.append((r, P[r["key"]], run.name))
    rnd = random.Random(a.seed)
    rnd.shuffle(items)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "RUBRIC.md").write_text(RUBRIC, encoding="utf-8")
    key = {}
    per = -(-len(items) // a.readers)
    for k in range(a.readers):
        part = items[k * per:(k + 1) * per]
        lines = [f"# 判定の資料 {k + 1:02d} ({len(part)} 項目)", "", "判定の基準は RUBRIC.md。", ""]
        for j, (r, p, run) in enumerate(part):
            iid = f"Q{k + 1:02d}-{j + 1:02d}"
            key[iid] = {"key": r["key"], "group": group_of(p), "run": run}
            typ = "段階的な推論" if p["type"] == "cot" else "対比"
            lines += ["---", "", f"## {iid} (型: {typ}、断片 {len(p['chunks'])} 個)", ""]
            for n, i in enumerate(p["chunks"]):
                c = C[i]
                lines += [f"### 断片 {n + 1} (文書: {c.get('doc')} / 見出し: {c.get('section')})", "", c["text"].strip(), ""]
                fl = facts.get((c["doc"], chunk_sec(c)), [])
                if fl:
                    lines += [f"#### 台帳 (断片 {n + 1} の項の事実)", ""] + fl + [""]
            lines += ["### 生成の出力", "", r["text"].strip(), ""]
        (out / f"packet_{k + 1:02d}.md").write_text("\n".join(lines), encoding="utf-8")
    json.dump(key, open(out / "blind_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"項目 {len(items)}、読み手 {a.readers} 人 → {out}")


def cmd_score(a):
    out = Path(a.out)
    key = json.load(open(out / "blind_key.json", encoding="utf-8"))
    res = {}
    for f in sorted(out.glob("results_*.json")):
        for r in json.load(open(f, encoding="utf-8")):
            res[r["id"]] = r
    by = collections.defaultdict(list)
    for iid, k in key.items():
        if iid in res:
            by[k["group"]].append(res[iid]); by["全体"].append(res[iid])
    rows = {}
    for g, rs in sorted(by.items()):
        n = len(rs)
        cnt = collections.Counter(r["verdict"] for r in rs)
        cats = collections.Counter(f["cat"] + ("重" if f["severity"] == "重い" else "軽") for r in rs for f in r.get("findings", []))
        rows[g] = {"本数": n, "重い": round(cnt["重い"] / n, 3), "軽い": round(cnt["軽い"] / n, 3), "問題なし": round(cnt["問題なし"] / n, 3),
                   "つながり": dict(collections.Counter(r.get("link") for r in rs)),
                   "全断片が要る": dict(collections.Counter(r.get("needs_all") for r in rs)),
                   "価値": dict(collections.Counter(r.get("value") for r in rs)), "指摘の分類": dict(cats)}
    missing = sorted(set(key) - set(res))
    json.dump({"rows": rows, "missing": missing}, open(out / "score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for g, r in rows.items():
        print(g, json.dumps(r, ensure_ascii=False))
    if missing:
        print("判定の無い項目:", missing)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--runs", required=True); m.add_argument("--out", required=True)
    m.add_argument("--src", default=str(D / "corpus_md_fig.jsonl"))
    m.add_argument("--readers", type=int, default=4); m.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"make": cmd_make, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
