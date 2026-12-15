#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""書き手の読み比べ用に、本文を書き手を伏せた名前で並べ直す (2026-11-21)。

  python3 scripts/dummy/blind_compare.py --tags gemma26b haiku55 --docs SDB-P102 SDB-S701 SDB-V401 --out data/dummy_main/blind_20261121

<out>/<文書>_X.md・<文書>_Y.md に、どちらの書き手かを乱数で入れ替えて書く。対応は <out>/key.json (読み終わるまで開かない)。
表題・表紙・改正来歴はスクリプトが付けた部分で両者同じなので、項の本文だけを書く。
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import ROOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
ap.add_argument("--tags", nargs=2, required=True)
ap.add_argument("--docs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261121)
a = ap.parse_args()
rng = random.Random(a.seed)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
key = {}
for doc in a.docs:
    order = list(a.tags); rng.shuffle(order)
    for label, tag in zip("XY", order):
        t = (Path(a.root) / f"docs_{tag}" / f"{doc}.md").read_text(encoding="utf-8")
        body = t[t.index("\n## "):]
        body = re.split(r"\n## 改正来歴", body)[0].strip()
        (out / f"{doc}_{label}.md").write_text(body + "\n", encoding="utf-8")
        key[f"{doc}_{label}"] = tag
        print(f"{doc}_{label}: {len(body):,} 字")
json.dump(key, open(out / "key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
