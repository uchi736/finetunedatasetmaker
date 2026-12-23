#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG (Synthesize-on-Graph, arXiv 2505.00979) の前半: 文脈グラフを作り、文書をまたぐ経路を選ぶ (2026-12-18)。

論文の 3.1〜3.2 と付録 A.7 (Algorithm 1・2) をそのまま実装する。生成 (3.3) は sog_agent_jobs.py / run_sog.py。

  extract : チャンクごとに LLM で重要なエンティティを抜き出す (論文 3.1.1)。OpenAI 互換の窓口へ送る。
            extract-make / extract-collect は同じ指示を Claude Code のエージェントに書かせる形 (窓口が混んでいるとき)
            チャンクの本文に表記が無いものは捨てる (言い換え・作り話のエンティティを残さない)
  embed   : チャンクの埋め込みを計算して保存する (論文 3.2.2 の類似度に使う)。正規化して保存する
  paths   : エンティティ→チャンクの対応 (3.1.2)、共起のグラフ (3.1.3)、起点ごとの探索 (3.2.1〜3.2.2)。
            起点のエンティティごとに起点チャンクを最大 S 個選び、深さ D まで、隣のエンティティのチャンクを
            起点チャンクとの類似度 (内積) で上位 W 個ずつ残す
  select  : 二次抽出と量の割り当て (3.2.3・Algorithm 1/2)。エンティティの使用回数の合計が少ない経路から取り、
            コーパスの網羅率 r に届くか l 本に達したら 1 つの束 (subset) を閉じる。l に達して r に届かないときは、
            使用回数の少ないエンティティを無作為に組にして対比 (CC) の経路を作る
  stats   : グラフと経路の集計を表示する

論文に値の無い設定の既定 (本実装で決めたもの):
  - 起点チャンクの上限 S=3、残す数 W=2、深さ D=2 (1 ホップと 2 ホップの両方を出す)
  - 文書をまたぐ: 経路に既に入った文書のチャンクは候補にしない (--cross-doc any で論文の素の動き)
  - エンティティの照合は表記の正規化 (NFKC・空白・英字の大小) だけ。別名の表は --alias で渡せる
  - 1 つの経路は同じチャンクを 2 度通らない。同じチャンクの集まりの経路は 1 本にまとめる

使い方 (リポジトリの直下で。ホストの python3 で動く: 標準ライブラリ + numpy):
  W=data/dummy_main_v3/aug/sog/graph
  python3 scripts/augment/sog_graph.py extract --src data/dummy_main_v3/corpus_md_fig.jsonl --work $W \\
      --docs-exclude data/dummy_main_v3/holdout_docs.txt --endpoint http://localhost:8000/v1 --model qwen4-35b-a3b
  python3 scripts/augment/sog_graph.py embed   --src ... --work $W --url http://localhost:8023 --model nvidia/Nemotron-3.5-Embed-1B-BF16
  python3 scripts/augment/sog_graph.py paths   --src ... --work $W --docs-exclude ...
  python3 scripts/augment/sog_graph.py select  --work $W --hop 1 --max-subsets 20
出力 (<work>/): entities.jsonl、emb.npy、paths_h1.jsonl・paths_h2.jsonl、graph_stats.json、
               selected_h<hop>.jsonl (1 行 1 経路、subset の番号つき)、select_stats_h<hop>.json
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import heapq
import json
import random
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

if __package__:
    from . import holdout as H
    from .sog_options import parse_extra_body
else:
    import holdout as H
    from sog_options import parse_extra_body


# ---------------------------------------------------------------- 共通
def read_jsonl(p: Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_chunks(src: str) -> list[dict]:
    return read_jsonl(Path(src))


def excluded_docs(path: str, corpus: list[dict]) -> set[str]:
    """評価用の除外一覧 (--docs-exclude) を読み、除外する文書 ID の集合を返す。パスが空なら空の集合。
    読み方は組み立てと SoG の画面と同じ holdout.read_doc_list に従う (BOM、# の注記、空白・「,」・「、」の区切り)。
    文書名に空白を含むコーパスのため、行全体がコーパスの文書 ID と一致する行は区切らずに 1 文書とする。そのため corpus
    (コーパスのチャンク) は必須である。一覧の ID をコーパスの文書と照らし、1 つも一致しなければ止め、一部が一致しなければ
    警告して続ける。"""
    if corpus is None:
        raise TypeError("excluded_docs には、コーパスのチャンク (corpus) を渡す。")
    if not path:
        return set()
    known = {c.get("doc") for c in corpus if c.get("doc")}
    try:
        ids = H.read_doc_list(path, known)
    except UnicodeDecodeError:
        raise SystemExit(f"評価用の除外一覧 {path} を UTF-8 として読み込めない。UTF-8 で保存する。") from None
    except OSError as e:
        raise SystemExit(f"評価用の除外一覧 {path} を読み込めない ({e.strerror or type(e).__name__})。") from None
    if not ids:
        raise SystemExit(f"評価用の除外一覧 {path} に文書 ID がない。")
    held, unknown = H.match_docs(ids, known)
    if not held:
        example = next((c["doc"] for c in corpus if c.get("doc")), "")
        raise SystemExit(f"評価用の除外一覧 {path} に、コーパスの文書と一致するものがない。1 行に 1 文書とし、"
                         f"コーパスの doc の値を記載する (例: {example})。")
    if unknown:
        print(f"注意: 評価用の除外一覧のうち {len(unknown)} 件がコーパスの文書と一致しない (除外されない): "
              f"{'、'.join(unknown[:5])}{' ほか' if len(unknown) > 5 else ''}", file=sys.stderr, flush=True)
    if not known - held:
        raise SystemExit("評価用の文書を除外すると、対象の文書がなくなる。")
    return held


def eligible(C: list[dict], excl: set[str], min_chars: int = 0) -> list[int]:
    """経路に使ってよいチャンクの番号 (取り置きの文書と、本文の短いチャンクを除く)。"""
    out = []
    for i, c in enumerate(C):
        if c.get("doc") in excl:
            continue
        body = c.get("text", "").split("\n", 1)[-1] if c.get("text", "").startswith("[") else c.get("text", "")
        if min_chars and len(body.strip()) < min_chars:
            continue
        out.append(i)
    return out


def norm_entity(s: str) -> str:
    """照合用の正規形: NFKC、空白を詰める、英字は小文字、前後の括弧・引用符・記号を外す。"""
    t = unicodedata.normalize("NFKC", str(s or ""))
    t = re.sub(r"\s+", "", t).lower()
    return t.strip("「」『』()[]【】〔〕<>\"'・、。,.:;")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).lower()


def post_json(url: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---------------------------------------------------------------- extract (論文 3.1.1)
EXTRACT_PROMPT = """次の文章は技術文書の一部である。この文章の重要なエンティティ (この文章が何について述べているかを表す名前) を抜き出してください。

## 抜き出すもの
- 機器・部位・材料・試験・検査・処理・手続・書類・様式・部門・会議・役職・設計の量・社内の用語・文書番号・規格番号・法令名などの名前
- 文章に書かれている表記のまま抜き出すこと。言い換え・要約・説明を付けない
## 抜き出さないもの
- 数値や値だけのもの (「86 dB 以下」など)、文の断片、「本規定」「本項」「事項」「場合」「次の各号」のような一般的すぎる語

## 出力
JSON の配列だけを出力する (前置きを書かない)。重要なものから順に最大 {k} 個。例: ["補機", "給水ポンプ", "SDB-G001", "設審"]

# 文章:
{text}"""


def parse_entities(raw: str) -> list[str]:
    """応答から JSON の配列を取り出す。壊れていれば「」や引用符で囲まれた語を拾う。"""
    raw = (raw or "").strip()
    m = re.search(r"\[.*\]", raw, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            return [str(x).strip() for x in arr if isinstance(x, (str, int, float)) and str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [x.strip() for x in re.findall(r'"([^"\n]{1,60})"', raw) if x.strip()]


def keep_in_text(ents: list[str], text: str, max_len: int = 40) -> tuple[list[str], list[str]]:
    """チャンクの本文に表記がある (正規形で部分一致する) エンティティだけを残す。(残す, 捨てる)。"""
    nt = norm_text(text)
    keep, drop, seen = [], [], set()
    for e in ents:
        n = norm_entity(e)
        if not n or len(n) > max_len or re.fullmatch(r"[\d.,%\-~〜()]+", n):
            drop.append(e)
            continue
        if n in seen:
            continue
        if n in nt:
            keep.append(e); seen.add(n)
        else:
            drop.append(e)
    return keep, drop


def cmd_extract(a):
    C = load_chunks(a.src)
    excl = excluded_docs(a.docs_exclude, C)                # 除外一覧の誤りは、書き出しの前に止める
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    out = work / "entities.jsonl"
    done = {r["idx"] for r in read_jsonl(out)}
    idxs = [i for i in eligible(C, excl) if i not in done]
    if a.limit:
        idxs = idxs[: a.limit]
    try:
        extra = parse_extra_body(a.extra_body)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    url = a.endpoint.rstrip("/") + "/chat/completions"
    print(f"抽出の対象 {len(idxs):,} チャンク (済み {len(done):,})  窓口 {url}  モデル {a.model}", flush=True)

    def one(i: int) -> dict:
        prompt = EXTRACT_PROMPT.format(k=a.max_entities, text=C[i]["text"])
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": a.max_tokens, **extra}
        for attempt in range(3):
            try:
                d = post_json(url, body, timeout=a.timeout)
                raw = d["choices"][0]["message"].get("content") or ""
                ents = parse_entities(raw)
                keep, drop = keep_in_text(ents, C[i]["text"])
                return {"idx": i, "doc": C[i].get("doc"), "entities": keep, "dropped": drop,
                        "model": a.model, "usage": d.get("usage", {}).get("completion_tokens")}
            except Exception as e:  # noqa: BLE001 (窓口の一時的な失敗はやり直す)
                err = repr(e)
                time.sleep(2 + 3 * attempt)
        return {"idx": i, "doc": C[i].get("doc"), "entities": [], "dropped": [], "error": err, "model": a.model}

    t0, n, n_err = time.time(), 0, 0
    with open(out, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(a.concurrency) as ex:
        for r in ex.map(one, idxs):
            if r.get("error"):
                n_err += 1
                continue                                   # 失敗は書かない (次の実行でやり直す)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
            n += 1
            if n % 100 == 0:
                el = time.time() - t0
                print(f"  {n:,}/{len(idxs):,}  {el/60:.1f} 分  残り約 {el/n*(len(idxs)-n)/60:.0f} 分", flush=True)
    print(f"完了 {n:,} 件、失敗 {n_err} 件 ({(time.time()-t0)/60:.1f} 分) → {out}")


def cmd_extract_make(a):
    """抽出をエージェントに書かせる仕事のファイルを作る。1 つの仕事に K チャンク。済んだチャンクは飛ばす。"""
    C = load_chunks(a.src)
    excl = excluded_docs(a.docs_exclude, C)                # 除外一覧の誤りは、書き出しの前に止める
    work = Path(a.work); (work / "extract_jobs").mkdir(parents=True, exist_ok=True)
    done = {r["idx"] for r in read_jsonl(work / "entities.jsonl")}
    idxs = [i for i in eligible(C, excl) if i not in done]
    head = EXTRACT_PROMPT.split("\n# 文章:")[0].replace("{k}", str(a.max_entities))
    start = len(list((work / "extract_jobs").glob("ext_*.md")))
    n = 0
    for j in range(0, len(idxs), a.per_job):
        name = f"ext_{start + n + 1:04d}"
        out_file = (work / "extract_out" / f"{name}.json").resolve()
        lines = [f"# エンティティ抽出の仕事 {name}", "",
                 "この後に並ぶチャンクのそれぞれについて、次の指示に従ってエンティティを抜き出す。", "",
                 head.replace("JSON の配列だけを出力する (前置きを書かない)。", "チャンクごとに JSON の配列にする。"), "",
                 "## 書き出しの形",
                 f"全チャンクの結果を 1 つの JSON オブジェクトにまとめ、Write ツールで {out_file} に書く。",
                 "鍵はチャンクの番号 (文字列)、値はエンティティの配列。例: {\"12\": [\"補機\", \"SDB-G001\"], \"13\": [...]}",
                 "全チャンク分の鍵があることを確かめてから書くこと。ほかのファイルは読まない・変えない。", ""]
        for i in idxs[j:j + a.per_job]:
            lines += ["---", f"## チャンク {i}", C[i]["text"].strip(), ""]
        (work / "extract_jobs" / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
        n += 1
    (work / "extract_out").mkdir(exist_ok=True)
    print(f"仕事 {n} 個 (1 つに {a.per_job} チャンク、計 {len(idxs)} チャンク) → {work / 'extract_jobs'}")


def cmd_extract_collect(a):
    C = load_chunks(a.src)
    work = Path(a.work)
    out = work / "entities.jsonl"
    done = {r["idx"] for r in read_jsonl(out)}
    want = set()
    for jf in (work / "extract_jobs").glob("ext_*.md"):
        want |= {int(x) for x in re.findall(r"^## チャンク (\d+)$", jf.read_text(encoding="utf-8"), re.M)}
    n = n_drop = n_bad = 0
    with open(out, "a", encoding="utf-8") as fh:
        for f in sorted((work / "extract_out").glob("ext_*.json")):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except json.JSONDecodeError:
                n_bad += 1; print(f"  読めない: {f.name}"); continue
            for k, ents in d.items():
                if not str(k).isdigit():
                    continue
                i = int(k)
                if i in done or i not in want or not isinstance(ents, list):
                    continue
                keep, drop = keep_in_text([str(x) for x in ents], C[i]["text"])
                fh.write(json.dumps({"idx": i, "doc": C[i].get("doc"), "entities": keep, "dropped": drop,
                                     "model": a.model, "job": f.stem}, ensure_ascii=False) + "\n")
                done.add(i); n += 1; n_drop += len(drop)
    missing = sorted(want - done)
    json.dump(missing, open(work / "extract_missing.json", "w"), ensure_ascii=False)
    print(json.dumps({"今回": n, "本文に無く捨てた語": n_drop, "読めないファイル": n_bad,
                      "済みの累計": len(done), "まだ無い": len(missing)}, ensure_ascii=False))


# ---------------------------------------------------------------- embed
def cmd_embed(a):
    C = load_chunks(a.src)
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    texts = [c["text"][: a.max_chars] for c in C]
    vecs = []
    t0 = time.time()
    for s in range(0, len(texts), a.batch):
        part = texts[s:s + a.batch]
        if a.backend == "v2embed":
            body = {"model": a.model, "input_type": "document", "embedding_types": ["float"], "truncate": "END",
                    "inputs": [{"content": [{"type": "text", "text": t}]} for t in part]}
            d = post_json(a.url.rstrip("/") + "/v2/embed", body)
            vecs += d["embeddings"]["float"]
        else:                                              # OpenAI 互換の /v1/embeddings (ruri など)
            d = post_json(a.url.rstrip("/") + "/v1/embeddings",
                          {"model": a.model, "input": [a.prefix + t for t in part]})
            vecs += [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])]
    E = np.asarray(vecs, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    np.save(work / "emb.npy", E)
    meta = {"model": a.model, "backend": a.backend, "n": len(C), "dim": int(E.shape[1]),
            "src": str(a.src), "sha1_texts": hashlib.sha1("\n".join(texts).encode()).hexdigest()}
    json.dump(meta, open(work / "emb_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"埋め込み {E.shape} ({time.time()-t0:.0f} 秒) → {work/'emb.npy'}")


# ---------------------------------------------------------------- グラフ (3.1.2〜3.1.3)
class Graph:
    """エンティティ ↔ チャンクの対応と共起。エンティティは正規形で束ね、表記は最も多いものを表示に使う。"""

    def __init__(self, ent_recs: list[dict], C: list[dict], allowed: set[int], alias: dict[str, str] | None = None,
                 string_match: bool = False, max_df: float = 0.0):
        alias = alias or {}
        surf: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        ents_of: dict[int, set[str]] = collections.defaultdict(set)
        for r in ent_recs:
            i = r["idx"]
            if i not in allowed:
                continue
            for e in r.get("entities", []):
                n = norm_entity(e)
                n = alias.get(n, n)
                if not n:
                    continue
                surf[n][e] += 1
                ents_of[i].add(n)
        if string_match:                               # 表記の一致でも対応を足す (論文には無い。比較用)
            texts = {i: norm_text(C[i]["text"]) for i in allowed}
            names = sorted(surf, key=len, reverse=True)
            for i, t in texts.items():
                for n in names:
                    if len(n) >= 2 and n in t:
                        ents_of[i].add(n)
        chunks_of: dict[str, set[int]] = collections.defaultdict(set)
        for i, es in ents_of.items():
            for n in es:
                chunks_of[n].add(i)
        self.dropped_hubs: list[tuple[str, int]] = []
        if max_df:
            lim = max_df * len(allowed) if max_df < 1 else max_df
            for n in [n for n, cs in chunks_of.items() if len(cs) > lim]:
                self.dropped_hubs.append((n, len(chunks_of[n])))
                for i in chunks_of.pop(n):
                    ents_of[i].discard(n)
        self.C = C
        self.allowed = allowed
        self.ents_of = {i: es for i, es in ents_of.items() if es}
        self.chunks_of = dict(chunks_of)
        self.label = {n: surf[n].most_common(1)[0][0] for n in self.chunks_of}
        self.doc = {i: C[i].get("doc", "") for i in range(len(C))}
        # 共起 (同じチャンクに現れる) の隣
        self.nb: dict[str, set[str]] = collections.defaultdict(set)
        for i, es in self.ents_of.items():
            for x in es:
                self.nb[x] |= es
        for x in self.nb:
            self.nb[x].discard(x)
        # 配列: エンティティ × チャンク の対応 (隣のチャンクの集まりを速く作るため)
        self.ents = sorted(self.chunks_of)
        self.eid = {n: k for k, n in enumerate(self.ents)}
        self.A = np.zeros((len(self.ents), len(C)), dtype=bool)
        for n, cs in self.chunks_of.items():
            self.A[self.eid[n], list(cs)] = True
        self.doc_ids = {}
        self.doc_of = np.array([self.doc_ids.setdefault(self.doc[i], len(self.doc_ids)) for i in range(len(C))])

    def stats(self) -> dict:
        df = collections.Counter({n: len(cs) for n, cs in self.chunks_of.items()})
        multi = [n for n, c in df.items() if c >= 2]
        multi_doc = [n for n in self.chunks_of if len({self.doc[i] for i in self.chunks_of[n]}) >= 2]
        return {"エンティティ": len(self.ents), "2 チャンク以上に現れる": len(multi),
                "2 文書以上に現れる": len(multi_doc),
                "エンティティを持つチャンク": len(self.ents_of), "対象のチャンク": len(self.allowed),
                "チャンクあたりのエンティティ (平均)": round(sum(map(len, self.ents_of.values())) / max(1, len(self.ents_of)), 2),
                "共起の辺": sum(map(len, self.nb.values())) // 2,
                "頻出の上位 15": [(self.label[n], c) for n, c in df.most_common(15)],
                "外した頻出のエンティティ": [(self.label.get(n, n), c) for n, c in self.dropped_hubs[:30]]}


# ---------------------------------------------------------------- 探索 (3.2.1〜3.2.2)
def traverse(G: Graph, S: np.ndarray, root: str, q0: int, depth: int, width: int, cross_doc: bool,
             rng: random.Random, use_sim: bool = True) -> list[list[tuple[str, int, float]]]:
    """起点 (root, q0) から深さ depth まで探索し、長さ 2〜depth+1 の経路をすべて返す。

    各段で、今のエンティティの隣 (共起) のエンティティが現れるチャンクを候補にし、起点チャンク q0 との
    類似度の上位 width 個を残す (論文の F_sim(q0, c))。use_sim=False は比較用の無作為の選び方。"""
    out = []
    frontier = [[(root, q0, 1.0)]]
    for _ in range(depth):
        nxt = []
        for path in frontier:
            cur = path[-1][0]
            used_e = {e for e, _, _ in path}
            nbs = [G.eid[x] for x in G.nb.get(cur, ()) if x not in used_e]
            if not nbs:
                continue
            mask = G.A[nbs].any(axis=0)
            for _, c, _ in path:
                mask[c] = False
                if cross_doc:
                    mask &= G.doc_of != G.doc_of[c]
            cand = np.flatnonzero(mask)
            if not len(cand):
                continue
            if use_sim:
                sc = S[q0, cand]
                top = cand[np.argsort(-sc, kind="stable")[:width]]
            else:
                top = np.array(rng.sample(list(cand), min(width, len(cand))))
            cur_nb = G.nb.get(cur, set())
            for c in top.tolist():
                # 橋になるエンティティ: 今のエンティティの隣で、候補のチャンクに現れるもの。最も珍しいものを取る
                br = [x for x in G.ents_of.get(c, ()) if x in cur_nb and x not in used_e]
                e = min(br, key=lambda x: (len(G.chunks_of[x]), x))
                nxt.append(path + [(e, c, float(S[q0, c]))])
        out += nxt
        frontier = nxt
    return out


def sec_of(c: dict) -> str | None:
    """チャンクの項の番号 (見出しの 3 段目の先頭の番号)。無ければ None。"""
    parts = (c.get("section") or "").split(" > ")
    if len(parts) >= 3:
        m = re.match(r"\s*(\d+)", parts[2])
        if m:
            return m.group(1)
    return None


def find_refs(text: str, pat: re.Pattern) -> list[tuple[str, str | None]]:
    """本文 (1 行目のパンくずを除く) にある文書の参照 (文書番号, 項の番号)。同じものは 1 つにまとめる。"""
    body = text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text
    out = []
    for m in pat.finditer(body):
        d = m.groupdict()
        r = (d["doc"], d.get("sec"))
        if r not in out:
            out.append(r)
    return out


def ref_paths(G: "Graph", S: np.ndarray, pat: re.Pattern, depth: int, width: int) -> list[list[tuple[str, int, float]]]:
    """参照の経路: 起点のチャンクが本文で参照している文書 (と項) のチャンクへ進む。候補は起点との類似度の上位 W 個。

    11/19 の計画の「リレーションを使う経路」のうち、文書をまたぐ参照リンクに当たる。グラフ (KG) が無いコーパスでは、
    本文の文書番号の参照を正規表現で拾い、見出しの番号で項まで解決する。経路の「エンティティ」には参照の表記を入れる。"""
    by_doc: dict[str, list[int]] = collections.defaultdict(list)
    by_sec: dict[tuple, list[int]] = collections.defaultdict(list)
    for i in sorted(G.allowed):
        by_doc[G.doc[i]].append(i)
        secs = {sec_of(G.C[i])} | set(re.findall(r"^(\d+)\.\s", G.C[i]["text"], re.M))   # 先頭のチャンクは本文の見出しで項を持つ
        for sc in secs:
            by_sec[(G.doc[i], sc)].append(i)
    refs = {i: find_refs(G.C[i]["text"], pat) for i in G.allowed}
    out = []
    for q0 in sorted(G.allowed):
        frontier = [[(G.doc[q0], q0, 1.0)]]
        for _ in range(depth):
            nxt = []
            for path in frontier:
                cur = path[-1][1]
                used_docs = {G.doc[c] for _, c, _ in path}
                for doc, sec in refs.get(cur, []):
                    if doc in used_docs or doc not in by_doc:
                        continue
                    cand = by_sec.get((doc, sec)) if sec else by_doc[doc]
                    if not cand:                       # 項が解決できない参照は飛ばす (文書の別の項へ進むと参照先の中身が無い)
                        continue
                    top = sorted(cand, key=lambda c: -S[q0, c])[:width]
                    label = f"{doc} の {sec}" if sec else doc
                    nxt += [path + [(label, c, float(S[q0, c]))] for c in top]
            out += nxt
            frontier = nxt
    return out


def cmd_paths(a):
    C = load_chunks(a.src)
    work = Path(a.work)
    allowed = set(eligible(C, excluded_docs(a.docs_exclude, C), a.min_chars))
    ent_recs = read_jsonl(work / "entities.jsonl")
    alias = json.load(open(a.alias, encoding="utf-8")) if a.alias else {}
    alias = {norm_entity(k): norm_entity(v) for k, v in alias.items()}
    G = Graph(ent_recs, C, allowed, alias, a.string_match, a.max_df)
    E = np.load(work / "emb.npy")
    if E.shape[0] != len(C):
        sys.exit(f"埋め込みの数 {E.shape[0]} がチャンクの数 {len(C)} と合わない (embed をやり直す)")
    S = E @ E.T
    rng = random.Random(a.seed)
    seen: dict[tuple, dict] = {}
    t0 = time.time()

    def gen():
        if a.ref_pattern:                                 # 参照の経路 (別の方式)
            yield from ref_paths(G, S, re.compile(a.ref_pattern), a.depth, a.width)
            return
        for root in G.ents:                               # すべてのエンティティを起点にする (論文 3.2.1)
            P = sorted(G.chunks_of[root])
            r2 = random.Random(f"{a.seed}:{root}")
            starts = P if len(P) <= a.start_per_entity else r2.sample(P, a.start_per_entity)
            for q0 in starts:
                yield from traverse(G, S, root, q0, a.depth, a.width, a.cross_doc == "require", r2, not a.no_sim)

    for path in gen():
        chunks = [c for _, c, _ in path]
        key = (len(path) - 1, tuple(sorted(chunks)))
        if key in seen:
            seen[key]["n_roots"] += 1
            continue
        seen[key] = {"hop": len(path) - 1, "chunks": chunks, "entities": [e for e, _, _ in path],
                     "labels": [G.label.get(e, e) for e, _, _ in path], "docs": [G.doc[c] for c in chunks],
                     "sims": [round(s, 4) for _, _, s in path[1:]],
                     # 橋のエンティティが前のチャンクにも現れるか (現れないと、つながりは第 3 のチャンクでの共起だけ)
                     "direct": [e in G.ents_of.get(path[k - 1][1], ()) for k, (e, _, _) in enumerate(path) if k],
                     "link": "ref" if a.ref_pattern else "cooc", "n_roots": 1}
    by_hop = collections.defaultdict(list)
    for v in seen.values():
        by_hop[v["hop"]].append(v)
    tag = a.tag
    for hop, ps in sorted(by_hop.items()):
        ps.sort(key=lambda p: (p["chunks"][0], p["chunks"]))
        with open(work / f"paths{tag}_h{hop}.jsonl", "w", encoding="utf-8") as fh:
            for k, p in enumerate(ps):
                fh.write(json.dumps({"pid": f"h{hop}{tag}-{k:06d}", **p}, ensure_ascii=False) + "\n")
    json.dump({"chunks": {n: sorted(cs) for n, cs in G.chunks_of.items()}, "labels": G.label},
              open(work / f"entity_chunks{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
    st = G.stats()
    st["設定"] = {k: v for k, v in vars(a).items() if k not in ("func",)}
    st["経路"] = {f"{h} ホップ": len(ps) for h, ps in sorted(by_hop.items())}
    for h, ps in sorted(by_hop.items()):
        cov = {c for p in ps for c in p["chunks"]}
        st[f"{h} ホップの経路が通るチャンク"] = f"{len(cov):,}/{len(allowed):,} ({len(cov)/len(allowed):.1%})"
        st[f"{h} ホップ: 橋が前のチャンクにも現れる割合"] = round(float(np.mean([all(p['direct']) for p in ps])), 3)
        st[f"{h} ホップ: 類似度の中央値"] = round(float(np.median([min(p['sims']) for p in ps])), 4)
    st["所要 (秒)"] = round(time.time() - t0, 1)
    json.dump(st, open(work / f"graph_stats{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- 二次抽出 (3.2.3・Algorithm 1/2)
def secondary_sampling(paths: list[dict], ent_chunks: dict[str, list[int]], n_chunks: int, r: float, l: int,
                       rng: random.Random, max_subsets: int = 0, with_cc: bool = True) -> list[dict]:
    """Algorithm 1 (SecondarySampling) と Algorithm 2 (BalancedSampling)。

    paths: 経路 (entities と chunks を持つ)。ent_chunks: エンティティ → チャンク (CC の組を作るため)。
    n_chunks: 網羅率の分母 (対象のチャンクの数)。r: 目標の網羅率。l: 1 つの束の標準の本数。
    返すのは束の並び。各束は {"cot": [経路], "cc": [経路], "coverage": 網羅率}。"""
    util: dict[str, int] = collections.defaultdict(int)
    for e in ent_chunks:
        util[e] = 0
    remaining = {k: p for k, p in enumerate(paths)}

    def score(k: int) -> int:
        return sum(util[e] for e in paths[k]["entities"])

    def build_heap():
        h = [(score(k), k) for k in remaining]
        heapq.heapify(h)
        return h

    subsets = []
    heap = build_heap()
    while remaining:
        cot, cc, covered = [], [], set()
        rr = 0.0
        while remaining:
            # 使用回数の合計が最も少ない経路を取る (論文: 降順に並べて末尾を pop)。値は古いことがあるので取り直す
            while True:
                s, k = heapq.heappop(heap)
                if k not in remaining:
                    continue
                s2 = score(k)
                if s2 != s:
                    heapq.heappush(heap, (s2, k)); continue
                break
            p = remaining.pop(k)
            cot.append(k)
            for e in p["entities"]:
                util[e] += 1
            covered |= set(p["chunks"])
            rr = len(covered) / n_chunks
            if rr >= r:
                break
            if len(cot) >= l:
                dr = (r - rr) / r
                kk, cut = int(dr * l), int((1 - dr) * l)
                back = cot[cut:]                       # 後ろの分を戻し、使用回数も戻す
                for b in back:
                    remaining[b] = paths[b]
                    for e in paths[b]["entities"]:
                        util[e] -= 1
                cot = cot[:cut]
                covered = {c for b in cot for c in paths[b]["chunks"]}
                if not with_cc:
                    kk = 0
                pool = [e for e in util if e in ent_chunks]   # 参照の表記など、グラフに無い名前は組にしない
                tie = {e: rng.random() for e in pool}  # 使用回数が同じものは無作為の順 (名前の順に偏らない)
                sparse = sorted(pool, key=lambda e: (util[e], tie[e]))[:kk]
                rng.shuffle(sparse)
                for x, y in zip(sparse[0::2], sparse[1::2]):   # 重複なしの無作為の組
                    cx, cy = rng.choice(ent_chunks[x]), rng.choice(ent_chunks[y])
                    if cx == cy:
                        continue
                    cc.append({"entities": [x, y], "chunks": [cx, cy]})
                    util[x] += 1; util[y] += 1
                    covered |= {cx, cy}
                rr = len(covered) / n_chunks
                heap = build_heap()                    # 使用回数を戻したので並びを作り直す
                break
        subsets.append({"cot": [paths[k] for k in cot], "cc": cc, "coverage": round(rr, 4)})
        if max_subsets and len(subsets) >= max_subsets:
            break
    return subsets


def cmd_select(a):
    work = Path(a.work)
    tag = a.tag
    paths = read_jsonl(work / f"paths{tag}_h{a.hop}.jsonl")
    st = json.load(open(work / f"graph_stats{tag}.json", encoding="utf-8"))
    n_chunks = st["対象のチャンク"]
    # CC の組に使うエンティティ → チャンク。経路に乗らない (1 チャンクにしか現れない) エンティティも含める。
    # 論文の CC は「グラフのつながりが乏しいエンティティ」を補うためのもの (3.3.1)
    ec = json.load(open(work / f"entity_chunks{tag}.json", encoding="utf-8"))
    ent_chunks, label = ec["chunks"], ec["labels"]
    l = a.l or n_chunks // (a.hop + 1)                    # 論文の既定: チャンクの数 / (ホップ数 + 1)
    subsets = secondary_sampling(paths, ent_chunks, n_chunks, a.r, l, random.Random(a.seed), a.max_subsets, not a.no_cc)
    C = load_chunks(a.src) if a.src else None
    out = work / f"selected{tag}_h{a.hop}.jsonl"
    n_cc = 0
    with open(out, "w", encoding="utf-8") as fh:
        for si, sub in enumerate(subsets):
            for p in sub["cot"]:
                fh.write(json.dumps({**p, "type": "cot", "subset": si}, ensure_ascii=False) + "\n")
            for k, p in enumerate(sub["cc"]):
                n_cc += 1
                rec = {"pid": f"cc{tag}-h{a.hop}-s{si:03d}-{k:04d}", "hop": 1, "type": "cc", "subset": si,
                       "chunks": p["chunks"], "entities": p["entities"], "labels": [label.get(e, e) for e in p["entities"]]}
                if C:
                    rec["docs"] = [C[c].get("doc", "") for c in p["chunks"]]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    use = collections.Counter()
    for sub in subsets:
        for p in sub["cot"] + sub["cc"]:
            use.update(p["chunks"])
    stats = {"ホップ": a.hop, "経路の総数": len(paths), "l": l, "r": a.r, "束の数": len(subsets),
             "束ごと (CoT 本数, CC 本数, 網羅率)": [(len(s["cot"]), len(s["cc"]), s["coverage"]) for s in subsets[:40]],
             "CC の総数": n_cc, "選んだ経路が通るチャンク": len(use),
             "チャンクの出現回数の分布 (回数: チャンク数)": dict(sorted(collections.Counter(use.values()).items())[:30])}
    json.dump(stats, open(work / f"select_stats{tag}_h{a.hop}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "束ごと (CoT 本数, CC 本数, 網羅率)"}, ensure_ascii=False, indent=1))
    print("先頭の束:", stats["束ごと (CoT 本数, CC 本数, 網羅率)"][:8])


def cmd_stats(a):
    work = Path(a.work)
    print(open(work / f"graph_stats{a.tag}.json", encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("extract")
    x.add_argument("--src", required=True); x.add_argument("--work", required=True)
    x.add_argument("--docs-exclude", default="")
    x.add_argument("--endpoint", default="http://localhost:8000/v1"); x.add_argument("--model", default="qwen4-35b-a3b")
    x.add_argument("--extra-body", default='{"reasoning_effort": "low"}')
    x.add_argument("--max-entities", type=int, default=15); x.add_argument("--max-tokens", type=int, default=1500)
    x.add_argument("--concurrency", type=int, default=8); x.add_argument("--timeout", type=int, default=300)
    x.add_argument("--limit", type=int, default=0)
    xm = sub.add_parser("extract-make", help="抽出をエージェントに書かせる仕事のファイルを作る")
    xm.add_argument("--src", required=True); xm.add_argument("--work", required=True)
    xm.add_argument("--docs-exclude", default=""); xm.add_argument("--per-job", type=int, default=60)
    xm.add_argument("--max-entities", type=int, default=15)
    xc = sub.add_parser("extract-collect", help="エージェントが書いた抽出を entities.jsonl に回収する")
    xc.add_argument("--src", required=True); xc.add_argument("--work", required=True)
    xc.add_argument("--model", default="claude-haiku-5-5")
    e = sub.add_parser("embed")
    e.add_argument("--src", required=True); e.add_argument("--work", required=True)
    e.add_argument("--backend", choices=["v2embed", "openai"], default="v2embed")
    e.add_argument("--url", default="http://localhost:8023"); e.add_argument("--model", default="nvidia/Nemotron-3.5-Embed-1B-BF16")
    e.add_argument("--prefix", default="", help="openai 形式のとき本文の前に付ける語 (ruri なら「検索文書: 」)")
    e.add_argument("--batch", type=int, default=16); e.add_argument("--max-chars", type=int, default=6000)
    p = sub.add_parser("paths")
    p.add_argument("--src", required=True); p.add_argument("--work", required=True)
    p.add_argument("--docs-exclude", default=""); p.add_argument("--min-chars", type=int, default=0)
    p.add_argument("--start-per-entity", type=int, default=3, help="論文の S: 起点のエンティティ 1 つあたりの起点チャンクの上限")
    p.add_argument("--width", type=int, default=2, help="論文の W: 各段で類似度の上位から残すチャンクの数")
    p.add_argument("--depth", type=int, default=2, help="論文の D: 探索の深さ (ホップ数の上限)")
    p.add_argument("--cross-doc", choices=["require", "any"], default="require")
    p.add_argument("--alias", default="", help="別名の表 (JSON: 表記 → 代表の表記)")
    p.add_argument("--string-match", action="store_true", help="LLM の抽出に加え、表記の一致でもエンティティをチャンクに対応させる")
    p.add_argument("--max-df", type=float, default=0.0, help="これより多くのチャンクに現れるエンティティをグラフから外す (1 未満は割合)")
    p.add_argument("--no-sim", action="store_true", help="類似度を使わず候補から無作為に選ぶ (比較用)")
    p.add_argument("--ref-pattern", default="",
                   help="参照の経路を作る (別の方式)。文書の参照の正規表現: 名前つきの組 doc (文書番号) と、あれば sec (項の番号)。"
                        "例 '(?P<doc>SDB-[A-Z]\\d{3})(?:\\s*の\\s*(?P<sec>\\d+))?'")
    p.add_argument("--seed", type=int, default=42); p.add_argument("--tag", default="")
    s = sub.add_parser("select")
    s.add_argument("--work", required=True); s.add_argument("--hop", type=int, default=1)
    s.add_argument("--src", default="", help="CC の経路に文書名を付けるため")
    s.add_argument("--r", type=float, default=1.0, help="論文の r: 束ごとの目標の網羅率")
    s.add_argument("--l", type=int, default=0, help="論文の l: 束の標準の本数 (0 = チャンクの数 / (ホップ数 + 1))")
    s.add_argument("--max-subsets", type=int, default=0); s.add_argument("--seed", type=int, default=42)
    s.add_argument("--no-cc", action="store_true", help="対比 (CC) の経路を作らない (参照の経路など、論文の共起の方式でないとき)")
    s.add_argument("--tag", default="")
    t = sub.add_parser("stats")
    t.add_argument("--work", required=True); t.add_argument("--tag", default="")
    a = ap.parse_args()
    {"extract": cmd_extract, "extract-make": cmd_extract_make, "extract-collect": cmd_extract_collect, "embed": cmd_embed, "paths": cmd_paths, "select": cmd_select, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
