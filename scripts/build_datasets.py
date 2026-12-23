# -*- coding: utf-8 -*-
"""ablation用の学習データセット2種を組み立てる。

  A: 原文 + SPA(7テンプレート)            → train_A_spa.jsonl
  B: A + 知識グラフ(edge + same_as)       → train_B_spa_graph.jsonl

SPA論文(単段プロンプト集で十分)と EntiGraph論文(グラフで知識を再配置)の主張を
同一コーパス上で比較するための素材。Bのみに含まれるのは「事実の組合せ」
(チャンク跨ぎ・多ホップ)で、SPAの7テンプレートは原理的にこれを生成しない。

仕上げ処理:
  - メタ参照の前置き除去（「原文の〜によれば、」等。グラフ側に0.6%残存）
  - 極端に短い/重複レコードの除去
  - パッキング（pack_sequences。トークン係数は実測0.74に修正済み）

2026-11-12 の見直しで追加:
  - 評価用に取り置いたチャンクの原文と、その書き換えを外す (既定で有効、--include-heldout で戻せる)
  - 原文のチャンクの 1 行目に文書名を付ける (--no-title-header で止められる)。
    チャンク分割で法令名が落ち、条番号がどの規格のものか分からなくなっていたため
  - SPA は第 2 版 (spa_v2.jsonl) があればそれを使う (--spa-file で指定可)
  ※ 知識グラフ由来の文は出典チャンクの番号を持たないため、取り置きの除外ができない (2026-12-23 に下記の本文の照合を足した)

2026-12-23 の見直しで変更:
  - 取り置きの判定を guards.heldout_indices から holdout.overlap に替えた (チャンクの側の割合だけでは、分割が違うと
    評価用の本文が大きいチャンクの一部や 2 つのチャンクに入ったまま残った)。外したチャンクの書き換え (src_idx) も外す
  - 出典の番号を持たない文章 (知識グラフ・辞書) と残った書き換えも、本文が評価用のチャンクと重なれば外す
  - 評価用のチャンクの一覧 (--heldout。既定は環境変数 CPT_HELDOUT、無ければ guards.DEFAULT_HELDOUT) が無い・読めないときは
    止める (従来は黙って何も外さなかった)。外さずに作るときは --include-heldout を明示する

使い方:
  python scripts/build_datasets.py                 # A/B両方
  python scripts/build_datasets.py --with-dict     # 辞書由来データも両方に含める
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "augment"))
import guards  # noqa: E402
import holdout as H  # noqa: E402
D = ROOT / "data" / "output" / "domain_cpt_corpus"
OUT = ROOT / "data" / "output"

# 「原文の〜によれば、」「原文のデータに基づくと、」等のメタ参照前置き。
# graph_to_text の制約で禁止しているが 0.6% 残るため機械的に除去する。
META_LEAD = re.compile(
    r"^(?:原文(?:の[^、。\n]{0,20})?(?:に(?:よれば|基づくと|よると)|において|では)、\s*"
    r"|提示され[^。\n]{0,40}[、。]\s*|ご提示[^。\n]{0,40}[、。]\s*"
    r"|以下[にで][^。\n]{0,40}(?:します|示す|述べる)[。：]\s*)"
)


def clean(text: str) -> str:
    t = META_LEAD.sub("", text.strip(), count=1).strip()
    # 除去で文頭が読点始まりになった場合の修復
    return re.sub(r"^[、。\s]+", "", t)


def load(path: Path, kind: str | None = None) -> list[dict]:
    if not path.exists():
        print(f"  ! 見つからない: {path.name}")
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        t = clean(r.get("text", ""))
        if len(t) < 60:
            continue
        rec = {"text": t, "kind": kind or r.get("kind", "?"), "source": r.get("source", "")}
        if "src_idx" in r:
            rec["src_idx"] = r["src_idx"]          # 取り置きの除外に使う
        out.append(rec)
    return out


def load_original(path: Path, title_header: bool) -> list[dict]:
    """原文のチャンク。番号 (src_idx) を持たせ、必要なら 1 行目に文書名を付ける。"""
    out = []
    for i, line in enumerate(l for l in open(path, encoding="utf-8") if l.strip()):
        r = json.loads(line)
        t = r.get("text", "").strip()
        if len(t) < 60:
            continue
        title = guards.title_for(r)
        # 見出しで分けたコーパス (corpus_v2) は 1 行目にパンくずがあるので付けない
        if title_header and title and title not in t[:200]:
            t = f"{title}\n{t}"
        out.append({"text": t, "kind": "original", "source": r.get("source", ""), "src_idx": i})
    return out


def load_heldout(path: str = "") -> tuple[str, list[str]]:
    """評価用のチャンクの一覧 (パス, 本文)。指定が無ければ環境変数 CPT_HELDOUT、それも無ければ guards.DEFAULT_HELDOUT。
    無い・読めないときは止める (黙って何も外さないことを防ぐ)。"""
    p = str(path or os.getenv("CPT_HELDOUT") or guards.DEFAULT_HELDOUT)
    try:
        return p, H.load_eval_texts(p)
    except OSError as e:
        raise SystemExit(f"評価用のチャンクの一覧 {p} を読み込めない ({e.strerror or type(e).__name__})。--heldout で一覧を指定する。"
                         "評価用のチャンクを含めて作るときは --include-heldout を付ける。") from None
    except ValueError as e:
        raise SystemExit(f"評価用のチャンクの一覧 {p} を読み込めない。{e}") from None


def overlap_ids(texts: list, ev: list[str]) -> set[int]:
    """本文が評価用のチャンクと重なる文章の番号 (holdout.overlap の既定の判定)。"""
    try:
        return set(H.overlap(texts, ev)) if texts else set()
    except ValueError as e:
        raise SystemExit(f"評価用のチャンクと照らせない。{e}") from None


def exclude_heldout(chunks: list[dict], ev: list[str], original: list[dict], spa: list[dict],
                    others: dict[str, list[dict]]) -> tuple[list[dict], list[dict], dict[str, list[dict]], dict]:
    """評価用のチャンクと本文が重なる原文のチャンクと、その書き換え (src_idx) を外す。出典の番号を持たない文章
    (others: 知識グラフ・辞書) と、残った書き換えも、本文が重なれば外す。(原文, SPA, others, 外した数)。"""
    held = overlap_ids(chunks, ev)
    n = {"取り置きのチャンク": len(held), "原文": len(original), "SPA (出典)": len(spa)}
    original = [r for r in original if r["src_idx"] not in held]
    spa = [r for r in spa if r.get("src_idx") not in held]
    n["原文"] -= len(original)
    n["SPA (出典)"] -= len(spa)
    hit = overlap_ids([r["text"] for r in spa], ev)
    spa = [r for k, r in enumerate(spa) if k not in hit]
    n["SPA (本文)"] = len(hit)
    out = {}
    for name, recs in others.items():
        hit = overlap_ids([r["text"] for r in recs], ev)
        out[name] = [r for k, r in enumerate(recs) if k not in hit]
        n[name] = len(hit)
    return original, spa, out, n


def dedupe(recs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in recs:
        h = hashlib.md5(r["text"].encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(r)
    return out


def stats(recs: list[dict], label: str) -> None:
    from collections import Counter
    ch = sum(len(r["text"]) for r in recs)
    print(f"\n=== {label} ===")
    print(f"  {len(recs):,}件 / {ch:,}字 / 推定{int(ch*0.74):,}トークン")
    c = Counter(r["kind"] for r in recs)
    for k, n in c.most_common():
        kc = sum(len(r["text"]) for r in recs if r["kind"] == k)
        print(f"    {k:22} {n:>6,}件 {kc:>10,}字")


def write_and_pack(recs: list[dict], name: str, max_seq_len: int) -> dict:
    from preprocess import pack_sequences
    raw = D / f"_{name}_raw.jsonl"
    with open(raw, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = OUT / f"{name}.jsonl"
    pack_sequences.process_jsonl(str(raw), str(out), max_seq_len=max_seq_len,
                                 separator="\n\n", shuffle=True)
    packed = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
    ch = sum(len(p["text"]) for p in packed)
    return {"file": out, "packs": len(packed), "chars": ch, "tokens": int(ch * 0.74)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-dict", action="store_true", help="辞書由来データも両方に含める")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--corpus", default="", help="原文のコーパス (既定: corpus_v2.jsonl があればそれ、無ければ corpus_clean.jsonl)")
    ap.add_argument("--spa-file", default="", help="SPA の出力 (既定: spa_v2.jsonl があればそれ、無ければ spa.jsonl)")
    ap.add_argument("--include-heldout", action="store_true", help="評価用に取り置いたチャンクも含める (評価用のチャンクの一覧を読まない)")
    ap.add_argument("--heldout", default="", help="評価用のチャンクの jsonl (既定は環境変数 CPT_HELDOUT、無ければ guards.DEFAULT_HELDOUT)。"
                                                  "ファイルが無ければ止める")
    ap.add_argument("--no-title-header", action="store_true", help="原文の 1 行目に文書名を付けない")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    held_path, ev = (None, None) if args.include_heldout else load_heldout(args.heldout)   # 一覧が無ければ読み込みの前に止める

    print("読み込み中...")
    corpus = Path(args.corpus) if args.corpus else (
        D / "corpus_v2.jsonl" if (D / "corpus_v2.jsonl").exists() else D / "corpus_clean.jsonl")
    print(f"  原文: {corpus.name}")
    original = load_original(corpus, title_header=not args.no_title_header)
    spa_path = Path(args.spa_file) if args.spa_file else (
        D / "spa_v2.jsonl" if (D / "spa_v2.jsonl").exists() else D / "spa.jsonl")
    print(f"  SPA: {spa_path.name}")
    spa = load(spa_path)
    # SPA の src_idx は、生成したときの原文のコーパスの行番号。別のコーパスで作った合成文は混ぜない
    made_from = {json.loads(l).get("corpus") for l in open(spa_path, encoding="utf-8") if l.strip()} - {None}
    if made_from and made_from != {corpus.name}:
        raise SystemExit(f"SPA の合成文 ({spa_path.name}) は {sorted(made_from)} から作られており、原文 {corpus.name} と合わない")
    g_edge = load(D / "graph_edge.jsonl")
    g_same = load(D / "graph_same_as.jsonl")
    dic = load(D / "dict_terms.jsonl", kind="dictionary") if args.with_dict else []
    if not args.include_heldout:
        chunks = [json.loads(l) for l in open(corpus, encoding="utf-8") if l.strip()]
        original, spa, rest, n = exclude_heldout(chunks, ev, original, spa,
                                                 {"知識グラフ (edge)": g_edge, "知識グラフ (same_as)": g_same, "辞書": dic})
        g_edge, g_same, dic = rest["知識グラフ (edge)"], rest["知識グラフ (same_as)"], rest["辞書"]
        print(f"  評価用のチャンク {Path(held_path).name} ({len(ev):,} 件) と重なる文章を除外: {n}")

    base = dedupe(original + spa + dic)
    both = dedupe(base + g_edge + g_same)
    stats(base, "データセットA: 原文 + SPA" + ("(+辞書)" if dic else ""))
    stats(both, "データセットB: A + 知識グラフ")

    print("\nパッキング中 (max_seq_len=%d)..." % args.max_seq_len)
    a = write_and_pack(base, "train_A_spa", args.max_seq_len)
    b = write_and_pack(both, "train_B_spa_graph", args.max_seq_len)

    ORIG_TOK = 1_370_572   # 原文コーパスの実測トークン数(Swallow)
    print("\n" + "=" * 62)
    print(f"{'':26}{'パック数':>9}{'文字数':>12}{'トークン':>12}{'原文倍率':>9}")
    for lbl, s in (("A: 原文+SPA", a), ("B: A+知識グラフ", b)):
        print(f"{lbl:26}{s['packs']:>9,}{s['chars']:>12,}{s['tokens']:>12,}"
              f"{s['tokens']/ORIG_TOK:>8.1f}倍")
    print("=" * 62)
    print(f"A: {a['file']}")
    print(f"B: {b['file']}")


if __name__ == "__main__":
    main()
