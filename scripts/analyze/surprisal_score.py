# -*- coding: utf-8 -*-
"""各専門用語のsurprisal(perplexity系)スコアをgemma logprobsで算出する。

LLM-as-judge(主観)に対し、客観的な量で「専門用語らしさ/学習価値」を測る試み。
- gemma vLLM の completions echo+logprobs でサブワード単位のlogprobを取得
- 中立担体文 と ドメイン担体文 の2文脈で計測
- 指標: 総surprisal / 平均(=logPPL) / 初頭トークン除外平均(語内結束) / 文脈差

出力: data/dict/_surprisal_scores.json （前回のLLM判定ラベル付き）
"""
from __future__ import annotations
import json, math, os, sys, io
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ENDPOINT = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
MODEL = "google/gemma-4-26B-A4B-it"
NEUTRAL = "次の言葉。"
DOMAIN = "発電用ボイラ・燃焼・材料・溶接・環境装置の技術文書。次の言葉。"
CONC = 6

client = OpenAI(base_url=ENDPOINT, api_key="EMPTY", timeout=60, max_retries=1)


def surprisal(prefix: str, term: str):
    """termのサブワードsurprisalを返す: (sum, mean_all, mean_intra, ntok)。"""
    r = client.completions.create(model=MODEL, prompt=prefix + term,
                                  max_tokens=0, echo=True, logprobs=0)
    lp = r.choices[0].logprobs
    toks, tlp = lp.tokens, lp.token_logprobs
    acc, span = "", []
    for i in range(len(toks) - 1, -1, -1):
        acc = toks[i] + acc
        span.insert(0, i)
        if acc.replace(" ", "") == term.replace(" ", "") or acc.endswith(term):
            break
    sur = [-tlp[i] for i in span if tlp[i] is not None]
    if not sur:
        return None
    mean_all = sum(sur) / len(sur)
    mean_intra = (sum(sur[1:]) / len(sur[1:])) if len(sur) > 1 else mean_all
    return sum(sur), mean_all, mean_intra, len(sur)


def score_term(rec):
    t = rec["headword"]
    try:
        n = surprisal(NEUTRAL, t)
        d = surprisal(DOMAIN, t)
        if not n or not d:
            return {**rec, "ok": False}
        return {**rec,
                "ok": True,
                "ntok": n[3],
                "sum_neu": round(n[0], 2), "mean_neu": round(n[1], 3), "intra_neu": round(n[2], 3),
                "sum_dom": round(d[0], 2), "mean_dom": round(d[1], 3), "intra_dom": round(d[2], 3),
                "ctx_diff": round(n[1] - d[1], 3)}
    except Exception as e:
        return {**rec, "ok": False, "err": type(e).__name__}


def main():
    terms = json.load(open("data/dict/terms_gihou_improved.json", encoding="utf-8"))["terms"]
    removed = {r["headword"] for r in json.load(open("data/dict/_removed_general.json", encoding="utf-8"))}
    recs = [{"headword": t["headword"], "domain": t.get("domain", ""),
             "label": "general" if t["headword"] in removed else "technical"} for t in terms]
    print(f"対象 {len(recs)}語 (general={sum(1 for r in recs if r['label']=='general')} / technical={sum(1 for r in recs if r['label']=='technical')})")

    out = []
    with ThreadPoolExecutor(max_workers=CONC) as ex:
        futs = {ex.submit(score_term, r): r for r in recs}
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 100 == 0:
                print(f"  {i}/{len(recs)}")
                sys.stdout.flush()
    json.dump(out, open("data/dict/_surprisal_scores.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    ok = sum(1 for o in out if o.get("ok"))
    print(f"完了: {ok}/{len(out)} 成功 → data/dict/_surprisal_scores.json")


if __name__ == "__main__":
    main()
