#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成役の違う拡張の出力を、どれがどの生成役か伏せて読むための資料を作る (2026-12-12)。

11/23 の抜き取り (aug_check/samples_<種類>.md、84 本) と同じチャンク・同じ型について、
複数の生成役の出力を並べる。読み手 1 人に、チャンク 7 個 × 生成役の数 の出力を混ぜて渡す。
同じチャンクの出力を同じ読み手が読むので、読み手ごとの厳しさの違いは生成役の比較に入りにくい。

  python3 scripts/dummy/blind_read_packets.py --arms qwen=aug/spa_qwen36.jsonl,opus-low=aug/pilot_claude/opus-low.jsonl,... \
      --out aug_check_pilot --readers 12
出力: <out>/packet_NN.md (読み手に渡す)、<out>/blind_key.json (伏せた番号 → 生成役・鍵。読み手には渡さない)、
      <out>/missing.json (検査で捨てられ読む物が無い出力)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data" / "dummy_main_v3"


def parse_samples(root: Path) -> dict[str, dict]:
    """samples_<種類>.md を項目ごとに分け、出力の手前 (原文・文脈・台帳) を取り出す。"""
    out = {}
    for k in ("文章", "表", "図"):
        txt = (root / "aug_check" / f"samples_{k}.md").read_text(encoding="utf-8")
        for block in txt.split("\n---\n")[1:]:
            m = re.search(r"^## (\S+) \(型: ([^/]+) / 文書: ([^)]+)\)", block.strip(), re.M)
            if not m:
                continue
            head, _, _ = block.partition("### 拡張の出力")
            body = head.strip().split("\n", 1)[1].strip()          # 「## 文章-01 (...)」の行を外す
            out[m.group(1)] = {"tpl_ja": m.group(2).strip(), "doc": m.group(3).strip(), "body": body}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--arms", required=True, help="名前=出力の jsonl (root からの相対) をカンマ区切りで")
    ap.add_argument("--out", default="aug_check_pilot")
    ap.add_argument("--readers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261212)
    a = ap.parse_args()
    root = Path(a.root); out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    key = json.load(open(root / "aug_check" / "samples_key.json", encoding="utf-8"))
    ctx = parse_samples(root)
    arms = {}
    for spec in a.arms.split(","):
        name, path = spec.split("=")
        arms[name] = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(root / path, encoding="utf-8") if l.strip()}
    rng = random.Random(a.seed)
    sids = sorted(key)
    rng.shuffle(sids)
    groups = [sids[i::a.readers] for i in range(a.readers)]
    blind, missing = {}, []
    for r, grp in enumerate(groups, 1):
        items = []
        for sid in grp:
            for name, texts in arms.items():
                t = texts.get(key[sid]["key"])
                if t is None:
                    missing.append({"sid": sid, "arm": name, "key": key[sid]["key"]})
                    continue
                items.append((sid, name, t))
        rng.shuffle(items)
        lines = [f"# 読む資料 {r:02d}\n",
                 "同じチャンクについて、生成役の違う出力が複数混ざっている。どれがどの生成役かは伏せてある。",
                 "1 本ずつ、原文 (と前の文脈・台帳) と照らして判定すること。\n"]
        for n, (sid, name, t) in enumerate(items, 1):
            bid = f"P{r:02d}-{n:02d}"
            blind[bid] = {"sid": sid, "arm": name, "key": key[sid]["key"], "tpl": key[sid]["tpl"], "kind": sid.split("-")[0]}
            c = ctx[sid]
            lines.append(f"\n---\n\n## {bid} (型: {c['tpl_ja']} / 文書: {c['doc']})\n")
            lines.append(c["body"] + "\n")
            lines.append("### 拡張の出力\n\n" + t.strip() + "\n")
        (out / f"packet_{r:02d}.md").write_text("\n".join(lines), encoding="utf-8")
    json.dump(blind, open(out / "blind_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(missing, open(out / "missing.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"読み手 {a.readers} 人、出力 {len(blind)} 本、読む物が無い出力 {len(missing)} 本 → {out}")


if __name__ == "__main__":
    main()
