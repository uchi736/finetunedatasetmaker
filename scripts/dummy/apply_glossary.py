#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""台帳の一般の用語を、社内の用語に置き換える (2026-11-22)。

世界の設定 (world.yaml) の glossary にある「一般の用語 → 社内の用語」を、台帳の事項の名前・値・項の題・説明・表・改正の説明に当てはめる。
文書の表題、事実の id、委ねる先の名前、法令の名前は変えない。用語集の文書 (ledger/glossary.yaml) も変えない。
置き換える前の台帳は --backup に写す。もう一度実行しても結果は変わらない (置き換えたあとの台帳には、一般の用語が残っていないため)。

  python3 scripts/dummy/apply_glossary.py [--root data/dummy_main] [--backup data/dummy_main/_v2_before_glossary] [--dry-run]
"""
import argparse
import collections
import re
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import ROOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
ap.add_argument("--backup", default=str(ROOT / "data/dummy_main/_v2_before_glossary"))
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
root = Path(a.root)
world = yaml.safe_load(open(root / "world.yaml", encoding="utf-8"))
pairs = sorted(((g["std"], g["term"]) for g in world["glossary"]), key=lambda x: -len(x[0]))      # 長い語から当てる
files = [f for f in sorted((root / "ledger").rglob("*.yaml")) if f.name != "glossary.yaml"]
if not a.dry_run and not Path(a.backup).exists():
    shutil.copytree(root / "ledger", Path(a.backup) / "ledger")
count = collections.Counter(); docs = collections.defaultdict(set)
for f in files:
    out = []
    doc = f.stem
    for line in open(f, encoding="utf-8").read().split("\n"):
        m = re.match(r"^doc:\s*(\S+)", line)
        if m:
            doc = m.group(1)
        if re.match(r"^title:", line) or line.lstrip().startswith("#"):          # 文書の表題 (行頭の title) と注釈は変えない
            out.append(line); continue
        # 委ねる先と法令の名前は、欄ごと守る (world の名前と一致している必要がある)
        keep = {}
        def hold(mm):
            k = f"\x00{len(keep)}\x00"; keep[k] = mm.group(0); return k
        line2 = re.sub(r"(external|law):\s*[^,}\n]+", hold, line)
        for std, term in pairs:
            n = line2.count(std)
            if n:
                line2 = line2.replace(std, term); count[std] += n; docs[std].add(doc)
        for k, v in keep.items():
            line2 = line2.replace(k, v)
        out.append(line2)
    if not a.dry_run:
        f.write_text("\n".join(out), encoding="utf-8")
for std, term in pairs:
    print(f"  {std} → {term}: {count[std]:,} か所・文書 {len(docs[std])} 本")
print(f"== 置き換え {sum(count.values()):,} か所 ({'試しのみ' if a.dry_run else '書き込み済み'})")
