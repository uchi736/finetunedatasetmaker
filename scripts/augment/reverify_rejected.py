# -*- coding: utf-8 -*-
"""捨てた合成文 (<出力>.rejected) を、今の採否の検査で判定し直す (2026-12-12)。

guards.verify の日付の読み方を直した (2013.05.14 を小数と読んでいた) ので、
その誤りで捨てた分を生成し直さずに拾う。採用済みの鍵と重なるものは拾わない。
拾った分は元の出力に混ぜず、別のファイル <出力>.rescued.jsonl に書く。

  python3 scripts/augment/reverify_rejected.py --src data/dummy_main_v3/corpus_md_fig.jsonl \
      --aug data/dummy_main_v3/aug/spa_qwen36.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guards  # noqa: E402
import run_spa as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--aug", required=True)
    a = ap.parse_args()
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    acc = [json.loads(l) for l in open(a.aug, encoding="utf-8") if l.strip()]
    ok_keys = {r["key"] for r in acc}
    model = acc[0].get("model", "") if acc else ""
    rej = [json.loads(l) for l in open(a.aug + ".rejected", encoding="utf-8") if l.strip()]
    before = collections.Counter(r["reason"] for r in rej)
    out, why_still = {}, collections.Counter()
    for x in rej:
        k = x["key"]
        if k in ok_keys or k in out or x["reason"] not in ("原文に無い数値", "原文に無い条番号"):
            continue
        i, tpl, s = k.split("|"); i = int(i); s = int(s)
        c = C[i]; title = guards.title_for(c)
        text, note = R.clean_output(guards.fix_kana_numerals(x["text"]))
        if text is None:
            why_still[note] += 1
            continue
        ctx = "\n".join(guards.context_for(C, i))
        ok, why, extra = guards.verify(text, c["text"] + "\n" + ctx, title, allow_new_numbers=tpl in R.ALLOW_NEW_NUMBERS)
        if not ok:
            why_still[why] += 1
            continue
        if title and title not in text:
            text = f"{title}\n{text}"
        rec = {"text": text, "kind": f"spa_{tpl}", "level": dict(R.TEMPLATES)[tpl], "key": k, "src_idx": i, "sample": s,
               "source": c.get("source", ""), "doc": c.get("doc", ""), "title": title, "ver": 2,
               "corpus": Path(a.src).name, "model": x.get("model", model), "rescued": "2026-12-12 日付の照合の修正"}
        if extra:
            rec["new_numbers"] = extra
        out[k] = rec
    dst = Path(a.aug + ".rescued.jsonl")
    with open(dst, "w", encoding="utf-8") as f:
        for r in out.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    final_rej = {x["key"] for x in rej if x["key"] not in ok_keys}
    print(json.dumps({"不採用の記録": len(rej), "理由": dict(before), "最終的に不採用の鍵": len(final_rej),
                      "拾えた鍵": len(out), "拾えた字数": sum(len(r["text"]) for r in out.values()),
                      "拾えた型": dict(collections.Counter(r["kind"] for r in out.values())),
                      "まだ落ちる理由": dict(why_still)}, ensure_ascii=False, indent=1))
    print(f"→ {dst}")


if __name__ == "__main__":
    main()
