# -*- coding: utf-8 -*-
"""知識グラフをテキスト化してCPT合成コーパスを作る（EntiGraph相当）。

入力は graphrag のフルグラフダンプ (jsonl.gz)。ノードにエンティティ、relにタイプ付き関係、
Documentノードに出典チャンクの本文(text)が入っているため、**生成を必ず原文で接地**できる。

3つの生成モード:
  edge : (A)-[REL]->(B) の関係を出典チャンクに基づいて説明   … EntiGraph Step2(ペア)相当
  path : A-[R1]->B-[R2]->C の連鎖を説明                      … EntiGraph トリプレット/多ホップ相当
  node : 高PageRankノードを近傍関係ごと説明                    … エンティティ・プロファイル

設計上の注意（先行実験の反省を反映）:
  - セマフォは **個々のLLM呼び出し単位** に置く（チェーン全体を包むと同時実行数が並列度まで落ちる）
  - バッチバリアを作らない（全件を1つのgatherに流しstraggler stallを消す）
  - インクリメンタル保存で再開可能（既存出力のkeyをスキップ）
  - 原文接地＋「原文にない情報を追加しない」制約でハルシネーションを抑制

2026-11-12 の見直しで追加:
  - 原文に文書名を添え、解説文にも文書名を書かせる (同名の用語が規格をまたいで 1 つにまとまるため、
    どの規格の定めかが分からない文ができていた)
  - edge で、二つの用語の両方が出てこない解説文は捨てる (関係の説明でなくチャンクの要約になっていた文が 23%)
  - 表のチャンクだけが出典の項目は対象から外す
  - 解説文の数値と条番号を原文と機械照合し、原文に無いものがあれば捨てる (--no-verify で止められる)
  - path に --cross-only を追加 (2 つの辺の出典チャンクが異なる連鎖だけ。チャンクをまたぐ内容はここでしか出ない)
  - 出力に出典チャンクの番号 (sc) を残す。捨てた文は <出力>.rejected に理由とともに残す

使い方:
  python scripts/augment/graph_to_text.py --mode edge --limit 20 --conc 8      # 試験
  python scripts/augment/graph_to_text.py --mode path --cross-only --limit 2000 --conc 8   # チャンクをまたぐ連鎖
  python scripts/augment/graph_to_text.py --mode edge --conc 8                 # 本実行
  python scripts/augment/graph_to_text.py --mode path --limit 50000 --conc 8
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import guards  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# graphrag のフルグラフのダンプ(出典の本文つき)。2026-11-08: 置き場を data/graph/ に移した(環境変数 GRAPH_DUMP で差し替え可)
GRAPH = Path(os.getenv("GRAPH_DUMP", str(ROOT / "data" / "graph" / "backup_full_graph_plant_scoped_hasbody_20260730.jsonl.gz")))
if not GRAPH.exists():   # 2026-11-12: 上の書き出しは機体に見当たらない。本文つきで残っている同日の書き出しを使う
    _fallback = ROOT.parents[1] / "graphrag" / "_bench" / "backup_full_graph_plant_20260730.jsonl.gz"  # リポジトリの 2 つ上
    if _fallback.exists():
        GRAPH = _fallback
OUT_DIR = ROOT / "data" / "output" / "domain_cpt_corpus"

# 構造的な関係（説明文にしても情報が薄い）は除外
STRUCTURAL = {"MENTIONS", "HAS_BODY", "DESCRIBED_IN", "SAME_AS"}

# 関係タイプ → 日本語表現（プロンプトの可読性を上げる）
REL_JA = {
    "HAS_ATTRIBUTE": "は…という属性・特性をもつ", "IS_A": "は…の一種である",
    "REQUIRES": "は…を必要とする", "PART_OF": "は…の一部である",
    "USES": "は…を使用する", "RELATED_TO": "は…と関連する",
    "HAS_STEP": "は…という手順を含む", "APPLIES_TO": "は…に適用される",
    "DEFINED_BY": "は…によって定義される", "AFFECTS": "は…に影響を与える",
    "ENABLES": "は…を可能にする", "CAUSES": "は…を引き起こす",
    "PREVENTS": "は…を防止する", "ISSUED_BY": "は…によって発行・制定される",
    "MANAGED_BY": "は…によって管理される", "OCCURRED_IN": "は…において発生した",
    "COMPARED_TO": "は…と比較される", "PRODUCES": "は…を生成・生産する",
    "MEASURED_BY": "は…によって測定される", "REFERENCES": "は…を参照する",
    "FOLLOWS": "は…に続く", "EXCLUDES": "は…を除外する",
    "REPLACES": "は…を置き換える", "REGISTERS": "は…を登録する",
    "OWNED_BY": "は…に所有される", "USED_IN": "は…において用いられる",
    "DETECTS": "は…を検出する", "CONTROLS": "は…を制御する",
    "REDUCES": "は…を低減する", "REMOVES": "は…を除去する",
}


def load_graph(path: Path):
    """ノード/意味的エッジ/チャンク本文/SAME_ASエッジを読み込む。"""
    nodes: dict[str, dict] = {}
    chunks: dict[str, str] = {}
    edges: list[dict] = []
    sa_edges: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("kind") == "node":
                p = d.get("props") or {}
                nid = p.get("id")
                if not nid:
                    continue
                labels = d.get("labels") or []
                if "Document" in labels and p.get("text"):
                    chunks[nid] = p["text"]
                nodes[nid] = {"labels": labels, "pr": p.get("pagerank") or 0.0,
                              "mc": p.get("mention_count") or 0}
            else:
                t = d.get("type")
                p = d.get("props") or {}
                rec = {"s": d.get("start_id"), "t": t, "e": d.get("end_id"),
                       "sc": p.get("source_chunks") or [],
                       "sl": d.get("start_labels") or [], "el": d.get("end_labels") or []}
                if t == "SAME_AS":
                    sa_edges.append(rec)      # 別名・同一視は same_as モードで扱う
                elif t not in STRUCTURAL:
                    edges.append(rec)
    return nodes, edges, chunks, sa_edges


def rel_phrase(t: str) -> str:
    return REL_JA.get(t, f"は…と「{t}」の関係にある")


def chunk_title(cid: str) -> str:
    """チャンク番号 (文書名__c0012) から文書名を引く。"""
    return guards.title_for({"doc": re.sub(r"__c\d+$", "", cid or "")})


def ground_text(chunks: dict[str, str], ids: list[str], max_chars: int = 2400) -> tuple[str, list[str]]:
    """出典チャンクの本文を文書名つきで連結する。表のチャンクは使わない。(本文, 文書名の一覧) を返す。"""
    parts, titles = [], []
    usable = [cid for cid in ids if chunks.get(cid) and not guards.is_table_chunk(chunks[cid])]
    if not usable:
        return "", []
    per = max_chars // min(len(usable), 3)          # チャンクごとに均等に割る (1 つ目だけで埋まるのを防ぐ)
    for cid in usable[:3]:
        title = chunk_title(cid)
        parts.append(f"【文書名: {title}】\n{chunks[cid].strip()[:per]}")
        if title not in titles:
            titles.append(title)
    return "\n---\n".join(parts), titles


SYS = ("あなたはボイラ・火力発電・圧力容器・材料・環境装置の技術文書を扱う専門家です。"
       "提供された原文に厳密に基づいて、正確な日本語の解説文を書きます。")

CONSTRAINT = (
    "制約:\n"
    "- 原文に書かれている事実のみを使うこと。原文にない情報・数値・固有名を追加してはならない。\n"
    "- 専門用語、数値、単位、規格番号、条番号は原文のまま正確に保つこと。\n"
    "- 「以上/以下/未満/超える」などの条件表現、「しなければならない/してはならない/することができる」の"
    "規範の別を原文のまま維持すること（言い換えると意味が反転するため）。\n"
    "- 「原文によると」等のメタな言い回しや前置き（「以下に説明します」等）を書かず、"
    "解説本文から直接始めること。\n"
    "- 文体は「だ・である」調とすること。\n"
    "- 関係が原文から読み取れない場合は、無理に断定せず原文から言える範囲で書くこと。\n"
    "- 原文の【文書名】を解説文の中で必ず示すこと。条番号を挙げるときは「文書名＋第○条」の形で書くこと。"
    "複数の文書にまたがるときは、どの内容がどの文書のものかを区別して書くこと。\n"
)


def build_prompt(mode: str, item: dict, chunks: dict) -> str | None:
    g, _ = ground_text(chunks, item["sc"])
    if not g or len(g) < 80:
        return None
    if mode == "edge":
        return (f"# 原文\n{g}\n\n"
                f"# 説明する関係\n「{item['s']}」{rel_phrase(item['t'])}「{item['e']}」\n\n"
                f"# 指示\n上記の関係について、原文に基づいて200〜400字の解説文を書いてください。"
                f"二つの用語がどう関係し、技術的にどのような意味をもつかを説明すること。"
                f"「{item['s']}」と「{item['e']}」の両方を必ず本文に書き、この二つの関係に絞ること"
                f"（原文のほかの内容の要約にしない）。\n\n{CONSTRAINT}")
    if mode == "path":
        chain = " → ".join(item["chain"])
        rels = " / ".join(item["rels"])
        return (f"# 原文\n{g}\n\n"
                f"# 説明する連鎖\n{chain}\n（関係: {rels}）\n\n"
                f"# 指示\n上記の用語の連鎖について、原文に基づいて250〜450字の解説文を書いてください。"
                f"各段の関係をつなげて、全体としてどういう技術的な筋道になるかを説明すること。\n\n{CONSTRAINT}")
    if mode == "node":
        rel_lines = "\n".join(f"- 「{item['id']}」{rel_phrase(t)}「{o}」" for t, o in item["rels"][:12])
        return (f"# 原文\n{g}\n\n"
                f"# 対象の用語\n{item['id']}（{'/'.join(item['labels']) or '概念'}）\n\n"
                f"# 原文から抽出された関係\n{rel_lines}\n\n"
                f"# 指示\n「{item['id']}」について、上記の関係を織り込みながら原文に基づいて300〜500字の"
                f"解説文を書いてください。定義、役割、他の要素との関係を含めること。\n\n{CONSTRAINT}")
    if mode == "same_as":
        # 抽出ノイズ対策: SAME_ASには「規格番号⇔対象物」のような同一でないペアや
        # 文脈依存の略記(新令/旧令)も混じるため、機械的に「同義」と断定させず、
        # 原文から読み取れる正しい関係として書かせる。
        return (f"# 原文\n{g}\n\n"
                f"# 対象のペア\n「{item['s']}」と「{item['e']}」\n\n"
                f"# 指示\nこの2つの表現の関係を、原文に基づいて100〜250字で説明してください。\n"
                f"- 同一の対象を指す別名・略称・正式名称・英語表記の関係であることが原文から読み取れる場合は、"
                f"その言い換え関係を明示すること（例:「AはBとも表記される」）。\n"
                f"- 文書内だけの略記（「以下「新令」という。」等）の場合は、どの文書でそう呼ばれるかを添えること。\n"
                f"- 同一ではない関係（規格とその対象物、様式番号と書類名など）の場合は、"
                f"「同じ」と書かずに原文に基づく正しい関係として説明すること。\n\n{CONSTRAINT}")
    return None


def make_items(mode: str, nodes, edges, chunks, limit: int, seed: int, cross_only: bool = False,
               max_mid_degree: int = 0) -> list[dict]:
    rnd = random.Random(seed)
    if mode == "same_as":
        # 文書内部ID(「〜#様式第二十六号」等)を含むペアは学習テキストに不適なので除外
        items = [{"key": f"sa|{x['s']}|{x['e']}", **x} for x in edges
                 if "#" not in (x["s"] or "") and "#" not in (x["e"] or "")
                 and "__c" not in (x["s"] or "") and "__c" not in (x["e"] or "")]
        rnd.shuffle(items)
    elif mode == "edge":
        items = [{"key": f"e|{x['s']}|{x['t']}|{x['e']}", **x} for x in edges]
        rnd.shuffle(items)
    elif mode == "path":
        adj = defaultdict(list)
        deg = defaultdict(int)
        for x in edges:
            adj[x["s"]].append(x)
            deg[x["s"]] += 1
            deg[x["e"]] += 1
        items = []
        for x in edges:
            # 中継の用語が「ボイラー」「容器」のような一般語だと、内容のつながらない連鎖になる。
            # つながりの多すぎる用語を中継にした連鎖は作らない (2026-11-12)
            if max_mid_degree and deg[x["e"]] > max_mid_degree:
                continue
            for y in adj.get(x["e"], []):
                if y["e"] == x["s"]:
                    continue
                xs, ys = (x["sc"] or []), (y["sc"] or [])
                cross = bool(xs) and bool(ys) and not (set(xs) & set(ys))
                if cross_only and not cross:
                    continue
                # チャンクをまたぐ連鎖では、両方の辺の出典を 1 つずつ必ず入れる
                sc = [xs[0], ys[0]] if cross else list(dict.fromkeys(xs + ys))[:3]
                items.append({
                    "key": f"p|{x['s']}|{x['e']}|{y['e']}",
                    "chain": [x["s"], x["e"], y["e"]],
                    "rels": [x["t"], y["t"]],
                    "sc": sc, "cross": cross,
                })
        # PageRank重み付けで重要な経路を優先
        items.sort(key=lambda it: -(nodes.get(it["chain"][1], {}).get("pr", 0)))
        head = items[: max(limit * 2, 2000)] if limit else items
        rnd.shuffle(head)
        items = head
    elif mode == "node":
        byn = defaultdict(list)
        scs = defaultdict(list)
        for x in edges:
            byn[x["s"]].append((x["t"], x["e"]))
            scs[x["s"]] += x["sc"]
        items = []
        for nid, rels in byn.items():
            if len(rels) < 2:
                continue
            items.append({"key": f"n|{nid}", "id": nid, "labels": nodes.get(nid, {}).get("labels", []),
                          "rels": rels, "sc": list(dict.fromkeys(scs[nid]))[:3],
                          "pr": nodes.get(nid, {}).get("pr", 0)})
        items.sort(key=lambda it: -it["pr"])
    else:
        raise SystemExit(f"unknown mode: {mode}")
    return items[:limit] if limit else items


async def main_async(args):
    from llm_factory import create_openai_client, get_model_name

    print(f"グラフ読込: {GRAPH.name}", flush=True)
    t0 = time.time()
    nodes, edges, chunks, sa_edges = load_graph(GRAPH)
    print(f"  ノード{len(nodes):,} / 意味的エッジ{len(edges):,} / SAME_AS{len(sa_edges):,} / "
          f"本文チャンク{len(chunks):,} ({time.time()-t0:.0f}s)", flush=True)
    if args.mode == "same_as":
        edges = sa_edges

    out = Path(args.out) if args.out else OUT_DIR / f"graph_{args.mode}_v2.jsonl"
    done = set()
    if out.exists():
        for line in open(out, encoding="utf-8"):
            try:
                done.add(json.loads(line).get("key"))
            except Exception:
                pass
    items = [it for it in make_items(args.mode, nodes, edges, chunks, args.limit, args.seed, args.cross_only,
                                         args.max_mid_degree)
             if it["key"] not in done]
    print(f"  mode={args.mode} 対象{len(items):,}件 (既存スキップ{len(done):,}) 並列{args.conc}", flush=True)
    if not items:
        return

    client = create_openai_client(async_mode=True)
    # サーバ飽和時の滞留防止（run_spa.pyと同じ理由）: 短timeout+1リトライ
    client = client.with_options(timeout=float(os.getenv("SPA_TIMEOUT", "120")), max_retries=1)
    model = get_model_name()
    sem = asyncio.Semaphore(args.conc)   # ← 呼び出し単位。チェーンを包まない
    lock = asyncio.Lock()
    fout = open(out, "a", encoding="utf-8")
    rej = open(str(out) + ".rejected", "a", encoding="utf-8")
    cnt = {"ok": 0, "skip": 0, "err": 0, "chars": 0, "bad": 0}
    bad_by: dict[str, int] = {}

    def check(it: dict, text: str, truncated: bool):
        """(採否, 理由)。途中切れ・用語の欠け・原文に無い数値と条番号を見る。"""
        if truncated:
            return False, "途中で切れた"
        if args.mode == "edge" and not (it["s"] in text and it["e"] in text):
            return False, "二つの用語の片方が出てこない"
        if args.mode == "path" and sum(1 for n in it["chain"] if n in text) < len(it["chain"]):
            return False, "連鎖の用語が出てこない"
        if not args.no_verify:
            g, titles = ground_text(chunks, it["sc"])
            names = " ".join(str(v) for v in (it.get("s"), it.get("e"), it.get("id"), *it.get("chain", [])) if v)
            ok, why, _ = guards.verify(text, g + "\n" + names, " ".join(titles))
            if not ok:
                return False, why
        return True, None
    t_start = time.time()

    async def work(it: dict):
        prompt = build_prompt(args.mode, it, chunks)
        if not prompt:
            cnt["skip"] += 1
            return
        async with sem:                   # ← LLM呼び出しだけを保護
            try:
                r = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
                    temperature=args.temp, max_tokens=args.max_tokens,
                )
                text = (r.choices[0].message.content or "").strip()
                truncated = r.choices[0].finish_reason == "length"
            except Exception as e:
                cnt["err"] += 1
                if cnt["err"] <= 5:
                    print(f"  ERR {type(e).__name__}: {str(e)[:90]}", flush=True)
                return
        if len(text) < 60:
            cnt["skip"] += 1
            return
        ok, why = check(it, text, truncated)
        if not ok:
            cnt["bad"] += 1
            bad_by[why] = bad_by.get(why, 0) + 1
            async with lock:
                rej.write(json.dumps({"key": it["key"], "reason": why, "text": text}, ensure_ascii=False) + "\n")
                rej.flush()
            return
        rec = {"text": text, "kind": f"graph_{args.mode}", "key": it["key"], "source": "graph",
               "sc": it["sc"], "ver": 2}
        if it.get("cross"):
            rec["cross"] = True
        async with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            cnt["ok"] += 1
            cnt["chars"] += len(text)
            if cnt["ok"] % 25 == 0:
                el = time.time() - t_start
                rate = cnt["ok"] / max(el, 1e-9)
                eta = (len(items) - cnt["ok"]) / max(rate, 1e-9) / 60
                print(f"  [{cnt['ok']}/{len(items)}] {rate*60:.0f}件/分 "
                      f"{cnt['chars']/max(el,1e-9):.0f}字/s skip{cnt['skip']} err{cnt['err']} "
                      f"経過{el/60:.1f}分 ETA{eta:.0f}分", flush=True)

    await asyncio.gather(*[work(it) for it in items])   # ← 単一gather、バリアなし
    fout.close()
    rej.close()
    el = time.time() - t_start
    print(f"不採用 {cnt['bad']} {bad_by}", flush=True)
    print(f"\n=== 完了 === 生成{cnt['ok']:,} / skip{cnt['skip']} / err{cnt['err']} / "
          f"{cnt['chars']:,}字 / {el/60:.1f}分 ({cnt['chars']/max(el,1e-9):.0f}字/s)", flush=True)
    print(f"出力: {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["edge", "path", "node", "same_as"], default="edge")
    ap.add_argument("--limit", type=int, default=0, help="0=全件")
    ap.add_argument("--conc", type=int, default=int(os.getenv("LLM_MAX_CONCURRENT", "8")))
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cross-only", action="store_true", help="path: 2 つの辺の出典チャンクが異なる連鎖だけ")
    ap.add_argument("--no-verify", action="store_true", help="数値と条番号の機械照合をしない")
    ap.add_argument("--max-mid-degree", type=int, default=30,
                    help="path: 中継の用語のつながりの数がこれを超える連鎖は作らない (0 で無効)")
    ap.add_argument("--out", default="", help="出力先 (既定は data/output/domain_cpt_corpus/graph_<mode>_v2.jsonl)")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
