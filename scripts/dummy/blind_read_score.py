#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""伏せて読んだ判定 (results_NN.json) を生成役ごとに集計する (2026-12-12)。

  python3 scripts/dummy/blind_read_score.py --dir data/dummy_main_v3/aug_check_pilot
出力: 標準出力と <dir>/score.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    blind = json.load(open(d / "blind_key.json", encoding="utf-8"))
    missing = json.load(open(d / "missing.json", encoding="utf-8"))
    res = {}
    for p in sorted(d.glob("results_*.json")):
        for r in json.load(open(p, encoding="utf-8")):
            res[r["id"]] = r
    lack = sorted(set(blind) - set(res))
    arms = sorted({v["arm"] for v in blind.values()})
    score = {}
    for arm in arms:
        ids = [i for i, v in blind.items() if v["arm"] == arm and i in res]
        n_miss = sum(1 for m in missing if m["arm"] == arm)
        v = collections.Counter(res[i]["verdict"] for i in ids)
        cat = collections.Counter((f.get("cat"), f.get("severity")) for i in ids for f in res[i].get("findings", []))
        heavy_items = collections.Counter(f.get("cat") for i in ids for f in res[i].get("findings", []) if f.get("severity") == "重い")
        by_kind = {}
        for k in ("文章", "表", "図"):
            kk = [i for i in ids if blind[i]["kind"] == k]
            vk = collections.Counter(res[i]["verdict"] for i in kk)
            by_kind[k] = {"n": len(kk), "重い": vk["重い"], "軽い": vk["軽い"], "問題なし": vk["問題なし"]}
        by_tpl = {}
        for i in ids:
            t = blind[i]["tpl"]
            by_tpl.setdefault(t, collections.Counter())[res[i]["verdict"]] += 1
        score[arm] = {"読んだ": len(ids), "検査で捨てられ読む物が無い": n_miss,
                      "重い": v["重い"], "軽い": v["軽い"], "問題なし": v["問題なし"],
                      "重いの割合": round(v["重い"] / max(1, len(ids)), 3), "問題なしの割合": round(v["問題なし"] / max(1, len(ids)), 3),
                      "分類": {f"{c}-{s}": n for (c, s), n in sorted(cat.items(), key=lambda x: (str(x[0][0]), str(x[0][1])))},
                      "重いの分類": dict(heavy_items), "種類別": by_kind, "型別": {t: dict(c) for t, c in sorted(by_tpl.items())}}
    json.dump({"未判定": lack, "生成役": score}, open(d / "score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"未判定 {len(lack)} 本")
    for arm, s in score.items():
        print(f"{arm:14s} 読んだ {s['読んだ']:3d} 捨て {s['検査で捨てられ読む物が無い']:2d}  重い {s['重い']:3d} ({s['重いの割合']:.1%})  "
              f"軽い {s['軽い']:3d}  問題なし {s['問題なし']:3d} ({s['問題なしの割合']:.1%})  {s['分類']}")


if __name__ == "__main__":
    main()
