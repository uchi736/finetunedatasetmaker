#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の生成 (論文 3.3) を OpenAI 互換の窓口 (vLLM の常駐モデルなど) で行う (2026-12-18)。

エージェントで書かせる sog_agent_jobs.py と同じ指示文 (build_prompt) と同じ検査 (check_output) を使う。
社内の環境のように、Claude Code のエージェントを使えず、常駐の LLM で作るときのためのもの。
追記で保存し、止めても同じ指定で起動し直せば続きから作る (済んだ鍵は飛ばす。不採用は --max-rejects 回まで)。

  python3 scripts/augment/run_sog.py --src data/dummy_main_v3/corpus_md_fig.jsonl \\
      --graph data/dummy_main_v3/aug/sog/graph --selected selected_h1.jsonl,selected_h2.jsonl --subsets 0-1 \\
      --out data/dummy_main_v3/aug/sog/local/sog_local.jsonl \\
      --endpoint http://localhost:8000/v1 --model qwen4-35b-a3b --extra-body '{"reasoning_effort": "low"}' --concurrency 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_spa as R  # noqa: E402
import sog_agent_jobs as J  # noqa: E402
from sog_options import parse_extra_body  # noqa: E402


def call(url: str, body: dict, timeout: int) -> tuple[str, str]:
    """(本文, 終わり方)。思考する LLM では思考の分も max_tokens に数えられ、足りないと本文が途中で切れるか空になる。"""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ch = json.load(r)["choices"][0]
        return ch["message"].get("content") or "", ch.get("finish_reason") or ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True); ap.add_argument("--graph", required=True)
    ap.add_argument("--selected", default="selected_h1.jsonl"); ap.add_argument("--subsets", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://localhost:8000/v1"); ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--extra-body", default="", help="要求に足す JSON (思考の指定など)")
    ap.add_argument("--temperature", type=float, default=0.7, help="論文の設定は 0.7")
    ap.add_argument("--max-tokens", type=int, default=8000, help="思考の分を含む。3000 では 4 本中 4 本が切れた (12/18、Qwen4 思考 low)"); ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--concurrency", type=int, default=4); ap.add_argument("--max-rejects", type=int, default=2)
    a = ap.parse_args()
    try:
        extra = parse_extra_body(a.extra_body)
    except ValueError as e:
        ap.error(str(e))
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    paths = J.load_selected(Path(a.graph), a.selected, a.subsets)
    if a.limit:
        paths = paths[: a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rej = Path(str(out) + ".rejected")
    done = {r["key"] for r in J.read_jsonl(out)}
    n_rej: dict[str, int] = {}
    for r in J.read_jsonl(rej):
        n_rej[r["key"]] = n_rej.get(r["key"], 0) + 1
    todo = [p for p in paths if f"{p['pid']}|{p['type']}" not in done and n_rej.get(f"{p['pid']}|{p['type']}", 0) < a.max_rejects]
    url = a.endpoint.rstrip("/") + "/chat/completions"
    print(f"対象 {len(todo):,} 本 (済み {len(done):,})  窓口 {url}  モデル {a.model}", flush=True)

    def one(p: dict) -> dict:
        body = {"model": a.model, "temperature": a.temperature, "max_tokens": a.max_tokens, **extra,
                "messages": [{"role": "system", "content": R.SYS}, {"role": "user", "content": J.build_prompt(C, p)}]}
        try:
            raw, fin = call(url, body, a.timeout)
        except Exception as e:  # noqa: BLE001
            return {"p": p, "error": repr(e)}
        if fin == "length":
            return {"p": p, "text": None, "note": "途中で切れた (出力の上限)", "extra": [], "raw": raw}
        text, note, extra_n = J.check_output(C, p, raw)
        return {"p": p, "text": text, "note": note, "extra": extra_n, "raw": raw}

    t0, n_ok, n_ng, n_err = time.time(), 0, 0, 0
    with open(out, "a", encoding="utf-8") as fa, open(rej, "a", encoding="utf-8") as fr, cf.ThreadPoolExecutor(a.concurrency) as ex:
        for r in ex.map(one, todo):
            p = r["p"]; key = f"{p['pid']}|{p['type']}"
            if r.get("error"):
                n_err += 1; continue
            if r["text"] is None:
                fr.write(json.dumps({"key": key, "reason": r["note"], "extra": r["extra"], "text": r["raw"]}, ensure_ascii=False) + "\n")
                n_ng += 1; continue
            docs = [C[i].get("doc", "") for i in p["chunks"]]
            fa.write(json.dumps({"text": r["text"], "kind": f"sog_{p['type']}", "key": key, "pid": p["pid"], "type": p["type"],
                                 "hop": p.get("hop", 1), "subset": p.get("subset"), "src_idxs": p["chunks"], "docs": docs,
                                 "doc": docs[0], "src_key": f"sog:{p['pid']}", "entities": p.get("labels") or p.get("entities"),
                                 "title": " / ".join(dict.fromkeys(J.doc_label(C[i]) for i in p["chunks"])),
                                 "corpus": Path(a.src).name, "model": a.model, "made_by": "openai-compatible"}, ensure_ascii=False) + "\n")
            fa.flush(); n_ok += 1
            if (n_ok + n_ng) % 50 == 0:
                print(f"  採用 {n_ok:,} 不採用 {n_ng:,} 失敗 {n_err}  {(time.time()-t0)/60:.1f} 分", flush=True)
    print(f"完了: 採用 {n_ok:,}、不採用 {n_ng:,}、窓口の失敗 {n_err} ({(time.time()-t0)/60:.1f} 分) → {out}")


if __name__ == "__main__":
    main()
