# -*- coding: utf-8 -*-
"""LLM確定の専門語をseedに、未収録候補から漏れ専門語を意味伝播で回収する。

標準SemReRank(高C-valueをseed)ではなく、LLMが確定した良質な専門語をseedにして、
辞書未収録の候補(=C-valueが取りこぼした低頻度語を含む)をruri埋め込みで類似度評価。
seedクラスタに意味的に近い候補ほど「漏れた専門語」の可能性が高い。
recall稼ぎの段(この後LLMで精度フィルタ)。

入力: data/dict/terms_gihou_final.json (seed), data/dict/_uncaught_pool.json (候補)
出力: data/dict/_recovered_ranked.json (候補をseed近接度で降順)
"""
from __future__ import annotations
import os, sys, io, json, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
EC = OpenAI(base_url=os.getenv("EMBED_BASE_URL", "http://localhost:8003/v1"), api_key="EMPTY", timeout=60, max_retries=2)
MODEL = "cl-nagoya/ruri-v3-310m"
BATCH = 64
CONC = 4


def embed_all(items: list[str]) -> np.ndarray:
    """itemsを埋め込み、(N,768)配列。バッチ並列。"""
    batches = [(i, items[i:i + BATCH]) for i in range(0, len(items), BATCH)]
    out: dict[int, list] = {}

    def do(idx_batch):
        idx, batch = idx_batch
        for attempt in range(3):
            try:
                r = EC.embeddings.create(model=MODEL, input=batch)
                return idx, [d.embedding for d in r.data]
            except Exception:
                time.sleep(2 * (attempt + 1))
        return idx, None

    done = 0
    with ThreadPoolExecutor(max_workers=CONC) as ex:
        for fut in as_completed([ex.submit(do, b) for b in batches]):
            idx, emb = fut.result()
            out[idx] = emb
            done += 1
            if done % 30 == 0:
                print(f"  embed {done}/{len(batches)} batch", flush=True)
    vecs = []
    for i in range(0, len(items), BATCH):
        e = out.get(i)
        if e is None:
            raise RuntimeError(f"embedding失敗 batch@{i}")
        vecs.extend(e)
    arr = np.array(vecs, dtype=np.float32)
    arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)
    return arr


def main():
    seeds = [t["headword"] for t in json.load(open("data/dict/terms_gihou_final.json", encoding="utf-8"))["terms"]]
    pool = json.load(open("data/dict/_uncaught_pool.json", encoding="utf-8"))
    cands = list(pool.keys())
    print(f"seed {len(seeds)} / 候補 {len(cands)}", flush=True)

    t0 = time.time()
    S = embed_all(seeds)
    print(f"seed埋め込み {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    C = embed_all(cands)
    print(f"候補埋め込み {time.time()-t0:.0f}s", flush=True)

    # 各候補の seed上位k 平均cos類似度
    k = 5
    sims = C @ S.T  # (n_cand, n_seed)
    topk = np.sort(sims, axis=1)[:, -k:]
    score = topk.mean(axis=1)
    nearest_idx = np.argsort(sims, axis=1)[:, -3:][:, ::-1]

    ranked = []
    for i, c in enumerate(cands):
        ranked.append({
            "term": c, "freq": pool[c], "score": round(float(score[i]), 4),
            "near_seeds": [seeds[j] for j in nearest_idx[i]],
        })
    ranked.sort(key=lambda x: -x["score"])
    json.dump(ranked, open("data/dict/_recovered_ranked.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n=== seed近接度ランキング 上位25 ===", flush=True)
    for r in ranked[:25]:
        print(f"  {r['score']:.3f} f={r['freq']:>2} {r['term']:24} ~ {r['near_seeds'][:2]}")
    print(f"\n保存: _recovered_ranked.json ({len(ranked)}語)", flush=True)


if __name__ == "__main__":
    main()
