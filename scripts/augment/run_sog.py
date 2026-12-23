#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の生成 (論文 3.3) を OpenAI 互換の窓口 (vLLM の常駐モデルなど) で行う (2026-12-18)。

エージェントで書かせる sog_agent_jobs.py と同じ指示文 (build_prompt) と同じ検査 (check_output) を使う。
社内の環境のように、Claude Code のエージェントを使えず、常駐の LLM で作るときのためのもの。
追記で保存し、止めても同じ指定で再度実行すると続きから作る (済んだ鍵は飛ばす。不採用は --max-rejects 回まで)。
生成条件 (モデル・LLM エンドポイント・追加の設定・temperature・max_tokens・コーパスと指示文・検査のスクリプトのハッシュ) を
<out>.settings.json に書き、再度実行したときに違えば止める (別の条件で作った行を 1 つのファイルに混ぜない)。
強制終了で書きかけになった末尾の行は、一括実行 (sog_pipeline.py) と同じ方法で修復してから続ける。
完成した応答 (finish_reason が stop で、本文がある) だけを検査に回す (incomplete)。
トークナイザ (sog_pipeline.Tokens と同じ場所) があれば、検査は長さをトークン数で確かめる (無ければ字数)。

  docker run --rm --memory=4g --memory-swap=4g --cpus=4 --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \\
      -v "$PWD:$PWD" -w "$PWD" cpt-pipeline-augment:dev python3 scripts/augment/run_sog.py \\
      --src data/dummy_main_v3/corpus_md_fig.jsonl \\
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
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_spa as R  # noqa: E402
import sog_agent_jobs as J  # noqa: E402
from sog_options import parse_extra_body  # noqa: E402


def request(url: str, body: dict, timeout: float) -> dict:
    """1 回のリクエスト。返すのは text (本文。無ければ空文字)、finish (finish_reason。無ければ None)、
    reasoning (思考の出力があったか)、tokens (usage.completion_tokens)、seconds (所要時間)。
    思考する LLM では思考の分も max_tokens に数えられ、足りないと本文が途中で切れるか空になる。"""
    t0 = time.time()
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.load(r)
    ch = res["choices"][0]
    msg = ch.get("message") or {}
    usage = res.get("usage") or {}
    return {"text": msg.get("content") or "", "finish": ch.get("finish_reason"),
            "reasoning": bool(msg.get("reasoning_content") or msg.get("reasoning")),
            "tokens": usage.get("completion_tokens"), "seconds": round(time.time() - t0, 1)}


def call(url: str, body: dict, timeout: float) -> tuple[str, str]:
    """(本文, 終わり方)。終わり方が無ければ空文字。"""
    r = request(url, body, timeout)
    return r["text"], r["finish"] or ""


def incomplete(r: dict) -> str | None:
    """完成していない応答の不採用の理由。完成した応答 (finish_reason が stop で、本文がある) なら None。
    stop 以外 (length・abort・値なしなど) は、本文がそろって見えても途中で終わった応答として検査に回さない。"""
    if r["finish"] == "length":
        return "途中で切れた (出力の上限)"
    if r["finish"] != "stop":
        return f"途中で終わった ({r['finish'] or '終了理由なし'})"
    if not r["text"].strip():
        return "本文なし (思考のみ)" if r["reasoning"] else "本文なし"
    return None


def resume_problem(cond: dict, previous: dict, ok: list, ng: list, paths: list[dict], name: str) -> str | None:
    """既存の出力に書き足してよいか。書き足せないときは理由。採否の行が無ければ、条件を変えてもよい (混ざる行が無い)。"""
    if not ok and not ng:
        return None
    chunks = {f"{p['pid']}|{p['type']}": p["chunks"] for p in paths}
    for r in ok + ng:
        k = r.get("key") if isinstance(r, dict) else None
        if not isinstance(k, str):
            return f"既存の出力 {name} に、鍵(key)のない行がある。"
        if k in chunks and r.get("src_idxs") is not None and r["src_idxs"] != chunks[k]:
            return f"既存の出力 {name} の行({k})と、選んだ経路のチャンクが一致しない。別の --out を指定する。"
    if previous:
        diff = [k for k, v in cond.items() if previous.get(k) != v]
        if diff:
            return f"既存の出力 {name} と生成条件が異なる({', '.join(diff)})。別の --out を指定する。"
        return None
    other = sorted({str(r.get("model")) for r in ok} - {cond["model"]})     # 生成条件の記録が無い旧版の出力は、行のモデル名だけを照らす
    if other:
        return f"既存の出力 {name} のモデル({', '.join(other)})が --model と異なる。別の --out を指定する。"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="チャンク分割済みの JSONL"); ap.add_argument("--graph", required=True, help="経路のフォルダ")
    ap.add_argument("--selected", default="selected_h1.jsonl", help="選んだ経路のファイル (「,」区切り)。既定: %(default)s")
    ap.add_argument("--subsets", default="", help="使う束の範囲 (例: 0-1)")
    ap.add_argument("--limit", type=int, default=0, help="先頭から使う経路の数 (0 は全部)")
    ap.add_argument("--out", required=True, help="採用の出力 (JSONL)。不採用は <out>.rejected、生成条件は <out>.settings.json")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1", help="既定: %(default)s")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="既定: %(default)s")
    ap.add_argument("--extra-body", default="", help="要求に足す JSON (思考の指定など)")
    ap.add_argument("--temperature", type=float, default=0.7, help="論文の設定は 0.7")
    ap.add_argument("--max-tokens", type=int, default=8000, help="思考の分を含む。3000 では 4 本中 4 本が切れた (12/18、Qwen4 思考 low)"); ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--concurrency", type=int, default=4); ap.add_argument("--max-rejects", type=int, default=2)
    a = ap.parse_args(argv)
    try:
        extra = parse_extra_body(a.extra_body)
    except ValueError as e:
        ap.error(str(e))
    import sog_pipeline as P   # 書きかけの行の修復・指示文と検査のハッシュ・コードの記録を、一括実行と共通にする
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    paths = J.load_selected(Path(a.graph), a.selected, a.subsets)
    if a.limit:
        paths = paths[: a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rej, note = Path(str(out) + ".rejected"), Path(str(out) + ".settings.json")
    cond = {"model": a.model, "endpoint": a.endpoint.rstrip("/"), "extra_body": extra, "temperature": a.temperature,
            "max_tokens": a.max_tokens, "corpus_sha256": P.L.sha256(a.src), "scripts": P.script_hashes()}
    try:
        ok_rows, ng_rows = P.read_lines(out), P.read_lines(rej)          # 照合が済むまでは、ファイルを変えない
        previous = P.read_json(note)
        problem = resume_problem(cond, previous, ok_rows, ng_rows, paths, out.name)
        if problem:
            raise P.JobError(problem)
        ok_rows, ng_rows = P.read_lines(out, resume=True), P.read_lines(rej, resume=True)
    except P.JobError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    if not previous and (ok_rows or ng_rows):
        print(f"注意: 既存の出力 {out.name} に生成条件の記録がないため、モデル名だけを照合した。", file=sys.stderr)
    tokens = P.Tokens()             # トークナイザがあれば、品質チェックは長さをトークン数で確かめる (無ければ字数)
    if tokens.note:
        print(f"注意: {tokens.note}", file=sys.stderr)
    count_tokens = tokens.counter()
    # token_mode は、この実行の長さの検査がトークン数 (実測) か字数 (推定値) か。照合する生成条件 (cond) には入れない
    P.write_json(note, {**cond, "code": P.code_info(), "token_mode": tokens.mode, "updated": time.time()})
    done = {r["key"] for r in ok_rows}
    n_rej = Counter(r["key"] for r in ng_rows)
    todo = [p for p in paths if f"{p['pid']}|{p['type']}" not in done and n_rej[f"{p['pid']}|{p['type']}"] < a.max_rejects]
    url = a.endpoint.rstrip("/") + "/chat/completions"
    print(f"対象 {len(todo):,} 本(済み {len(done):,} 本)。LLM エンドポイント {url}、モデル {a.model}", flush=True)

    def one(p: dict) -> dict:
        body = {"model": a.model, "temperature": a.temperature, "max_tokens": a.max_tokens, **extra,
                "messages": [{"role": "system", "content": R.SYS}, {"role": "user", "content": J.build_prompt(C, p)}]}
        try:
            res = request(url, body, a.timeout)
        except Exception as e:  # noqa: BLE001
            return {"p": p, "error": repr(e)}
        info = {"finish_reason": res["finish"], "completion_tokens": res["tokens"], "seconds": res["seconds"]}
        why = incomplete(res)
        if why:
            return {"p": p, "text": None, "note": why, "extra": [], "raw": res["text"], **info}
        if count_tokens is None:
            text, note_, extra_n = J.check_output(C, p, res["text"])
        else:
            text, note_, extra_n = J.check_output(C, p, res["text"], count_tokens=count_tokens)
        return {"p": p, "text": text, "note": note_, "extra": extra_n, "raw": res["text"], **info}

    t0, n_ok, n_ng, n_err = time.time(), 0, 0, 0
    with open(out, "a", encoding="utf-8") as fa, open(rej, "a", encoding="utf-8") as fr, cf.ThreadPoolExecutor(a.concurrency) as ex:
        for r in ex.map(one, todo):
            p = r["p"]; key = f"{p['pid']}|{p['type']}"
            if r.get("error"):
                n_err += 1; continue
            if r["text"] is None:                           # 不採用も 1 行ごとに書き切る (強制終了で消えると、上限を超えて再度生成するため)
                fr.write(json.dumps({"key": key, "reason": r["note"], "extra": r["extra"], "text": r["raw"], "src_idxs": p["chunks"],
                                     "finish_reason": r["finish_reason"], "completion_tokens": r["completion_tokens"],
                                     "seconds": r["seconds"]}, ensure_ascii=False) + "\n")
                fr.flush(); n_ng += 1; continue
            docs = [C[i].get("doc", "") for i in p["chunks"]]
            fa.write(json.dumps({"text": r["text"], "kind": f"sog_{p['type']}", "key": key, "pid": p["pid"], "type": p["type"],
                                 "hop": p.get("hop", 1), "subset": p.get("subset"), "src_idxs": p["chunks"],
                                 "sections": [C[i].get("section") for i in p["chunks"]], "docs": docs,
                                 "doc": docs[0], "src_key": f"sog:{p['pid']}", "entities": p.get("labels") or p.get("entities"),
                                 "title": " / ".join(dict.fromkeys(J.doc_label(C[i]) for i in p["chunks"])),
                                 "corpus": Path(a.src).name, "model": a.model, "made_by": "openai-compatible"}, ensure_ascii=False) + "\n")
            fa.flush(); n_ok += 1
            if (n_ok + n_ng) % 50 == 0:
                print(f"  採用 {n_ok:,} 不採用 {n_ng:,} 失敗 {n_err}  {(time.time()-t0)/60:.1f} 分", flush=True)
    print(f"完了: 採用 {n_ok:,}、不採用 {n_ng:,}、リクエストの失敗 {n_err}、所要 {(time.time()-t0)/60:.1f} 分 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
