#!/usr/bin/env python3
"""図を読み取った文章を、本文で最初にその図に触れるチャンクに差し込む。

ダミー文書の図の値は本文に無い (図にだけある) ため、差し込まないと学習データに図の中身が入らない。
元のチャンク (corpus_md.jsonl) は変えず、別のファイルに書く。

使い方:
  python3 scripts/dummy/insert_fig_text.py --chunks data/dummy_main_v3/corpus_md.jsonl \
      --figs-text data/dummy_main_v3/figs_text_qwen36_v2.jsonl --out data/dummy_main_v3/corpus_md_fig.jsonl
"""
import argparse, json, re
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True); ap.add_argument("--figs-text", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    figs = {}
    for l in open(a.figs_text, encoding="utf-8"):
        r = json.loads(l)
        if "error" not in r and r.get("text", "").strip():
            doc, no = r["fig"].rsplit("-F", 1)                    # A502-F1 → 文書 SDB-A502 の図 1
            figs[("SDB-" + doc, int(no))] = r
    rows = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    by_doc = defaultdict(list)
    for i, r in enumerate(rows):
        by_doc[r["doc"]].append(i)
    done, miss = 0, []
    for (doc, no), f in sorted(figs.items()):
        pat = re.compile(rf"図\s*{no}(?!\d)")
        hit = next((i for i in by_doc.get(doc, []) if pat.search(rows[i]["text"].split("\n", 1)[-1])), None)
        if hit is None:
            miss.append(f["fig"]); continue
        paras = rows[hit]["text"].split("\n\n")
        k = next(j for j, p in enumerate(paras) if pat.search(p) and not (j == 0 and p.startswith("[")) or pat.search(p.split("\n", 1)[-1]))
        block = f"図 {no} {f.get('caption', '')}".strip() + "\n" + re.sub(r"\n{2,}", "\n", f["text"].strip())
        paras.insert(k + 1, block)                                 # 図に触れる段落のすぐ後 (HTML で図を置いた位置と同じ)
        rows[hit]["text"] = "\n\n".join(paras)
        rows[hit]["fig"] = f["fig"]; rows[hit]["fig_reader"] = f.get("model", "")
        done += 1
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"図 {len(figs)} 枚のうち {done} 枚を差し込んだ。差し込み先が見つからない図: {miss or 'なし'}")
    print(f"書いた: {a.out} ({len(rows):,} チャンク)")


if __name__ == "__main__":
    main()
