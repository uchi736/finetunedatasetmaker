# -*- coding: utf-8 -*-
"""SPA の拡張を Claude (Message Batches API) で作る (2026-12-12)。

run_spa.py (手元の vLLM に 1 件ずつ送る) と同じプロンプト・同じ採否の検査・同じ出力の形で、
生成だけを Claude の一括処理に替える。一括処理は通常の半額で、多くは 1 時間以内に終わる。

  - プロンプトの組み立て、前置きの除去、数値と条番号の照合は run_spa.py の関数をそのまま使う
  - 投入したバッチは <出力>.batches.jsonl に記録する。止まっても同じ指定で起動し直せば、
    結果を取っていないバッチの結果を先に取り、済んだ件は送らない
  - 応答の usage を <出力>.usage.jsonl に残し、費用を積算する。投入の前に見込みを出し、
    --max-usd を超える見込みなら送らない
  - Opus 5.5 は思考を止められない (thinking の disabled は 400)。深さは --effort で決める。
    温度などの指定も 400 になるので送らない。2 本目以降の違いは run_spa.py と同じく重点の切り替えで出す

使い方 (コンテナ cpt-pipeline-augment:dev の中、リポジトリの直下で。鍵は環境変数 ANTHROPIC_API_KEY):
  # 試作: 抜き取りの鍵 (samples_key.json の key) だけを作る
  python3 scripts/augment/run_spa_claude.py --src data/dummy_main_v3/corpus_md_fig.jsonl \
      --keys-file data/dummy_main_v3/aug_check/samples_key.json \
      --model claude-sonnet-5-5 --effort low --out data/dummy_main_v3/aug/pilot_claude/sonnet-low.jsonl --max-usd 5
  # 量産: 取り置き以外の全チャンク × 7 種 × 本数 (run_spa_passes.sh と同じ対象)
  python3 scripts/augment/run_spa_claude.py --src ... --samples 2 --include-tables --min-chars 120 \
      --docs-exclude data/dummy_main_v3/holdout_docs.txt --model ... --out ... --max-usd 300
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guards  # noqa: E402
import run_spa as R  # noqa: E402

# 100 万トークンあたりのドル (入力, 出力)。一括処理はこの半額。思考のトークンは出力として数えられる
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
TOK_PER_CHAR_IN = 0.98      # 2026-12-12 に count_tokens で実測 (原文のチャンク 0.98、拡張の出力 0.92)
TPL_INDEX = {t: n for n, (t, _) in enumerate(R.TEMPLATES)}


def batch_price(model: str) -> tuple[float, float]:
    p = PRICE[model]
    return p[0] / 2, p[1] / 2


def cost_of(usage: dict, model: str) -> float:
    pi, po = batch_price(model)
    return usage.get("input_tokens", 0) / 1e6 * pi + usage.get("output_tokens", 0) / 1e6 * po


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def custom_id(job: dict) -> str:
    return f"s{job['idx']}-{TPL_INDEX[job['tpl']]}-{job['sample']}"


def make_jobs(chunks: list[dict], args) -> list[dict]:
    if args.keys_file:
        raw = json.load(open(args.keys_file, encoding="utf-8"))
        keys = [v["key"] for v in raw.values()] if isinstance(raw, dict) else [x if isinstance(x, str) else x["key"] for x in raw]
        jobs = []
        for k in keys:
            i, t, s = k.split("|")
            jobs.append({"key": k, "idx": int(i), "tpl": t, "sample": int(s)})
        if args.docs_exclude:                    # 抜き取りの鍵でも、評価用の除外文書のチャンクは送らない
            held = R.excluded_docs(chunks, args.docs_exclude)
            n0 = len(jobs)
            jobs = [j for j in jobs if chunks[j["idx"]].get("doc") not in held]
            print(f"評価用の除外文書のチャンクを外した: {n0 - len(jobs):,} 件", flush=True)
        return jobs
    # 除外は select_chunks で文書ごとに直接行う (除外後の文書の一覧を渡すと、一覧が空のとき全文書が対象になった)
    ns = argparse.Namespace(include_heldout=True, heldout=None, docs="", docs_exclude=args.docs_exclude, idx="",
                            min_chars=args.min_chars, include_tables=args.include_tables, limit=args.limit)
    keep, skipped = R.select_chunks(chunks, ns)
    names = [t for t, _ in R.TEMPLATES]
    if args.templates:
        want = {x.strip() for x in args.templates.split(",")}
        names = [n for n in names if n in want]
    print(f"全 {len(chunks):,} チャンク → 対象 {len(keep):,} (外した数 {skipped})", flush=True)
    return [{"key": f"{i}|{n}|{s}", "idx": i, "tpl": n, "sample": s}
            for s in range(args.sample_from, args.samples) for i in keep for n in names]


class Runner:
    def __init__(self, args, chunks):
        import anthropic
        self.a = args
        self.C = chunks
        self.client = anthropic.Anthropic(max_retries=4)
        self.out = Path(args.out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.rej_path = Path(str(self.out) + ".rejected")
        self.usage_path = Path(str(self.out) + ".usage.jsonl")
        self.batch_path = Path(str(self.out) + ".batches.jsonl")
        self.system = R.SYS + ("\n" + args.system_suffix if args.system_suffix else "")

    # ---- 記録 ----
    def spent(self) -> float:
        return sum(cost_of(u, u.get("model", self.a.model)) for u in read_jsonl(self.usage_path))

    def done_keys(self) -> set[str]:
        done = {r.get("key") for r in read_jsonl(self.out)}
        n_rej: dict[str, int] = {}
        for r in read_jsonl(self.rej_path):
            n_rej[r.get("key")] = n_rej.get(r.get("key"), 0) + 1
        gave_up = {k for k, n in n_rej.items() if n >= self.a.max_rejects}
        return done | gave_up

    def open_batches(self) -> list[dict]:
        rows = read_jsonl(self.batch_path)
        consumed = {r["batch_id"] for r in rows if r.get("consumed")}
        return [r for r in rows if r.get("batch_id") and not r.get("consumed") and r["batch_id"] not in consumed]

    # ---- 依頼の組み立て ----
    def params(self, job: dict) -> dict:
        p = {
            "model": self.a.model,
            "max_tokens": self.a.max_tokens,
            "system": self.system,
            "messages": [{"role": "user", "content": R.build_prompt(job["tpl"], self.C, job["idx"], job["sample"])}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.a.effort},
        }
        return p

    def estimate(self, jobs: list[dict]) -> tuple[float, int, int]:
        n_in = 0
        for j in jobs:
            n_in += int((len(self.system) + len(R.build_prompt(j["tpl"], self.C, j["idx"], j["sample"]))) * TOK_PER_CHAR_IN)
        # 出力の見込み: 済んだ分の実績の平均があればそれ、無ければ --est-out
        us = read_jsonl(self.usage_path)
        per = (sum(u.get("output_tokens", 0) for u in us) / len(us)) if us else self.a.est_out
        n_out = int(per * len(jobs))
        pi, po = batch_price(self.a.model)
        return n_in / 1e6 * pi + n_out / 1e6 * po, n_in, n_out

    def submit(self, jobs: list[dict]):
        for s in range(0, len(jobs), self.a.batch_size):
            part = jobs[s:s + self.a.batch_size]
            reqs = [{"custom_id": custom_id(j), "params": self.params(j)} for j in part]
            b = self.client.messages.batches.create(requests=reqs)
            row = {"batch_id": b.id, "n": len(reqs), "model": self.a.model, "effort": self.a.effort,
                   "created": time.strftime("%F %T"), "keys": [j["key"] for j in part]}
            with open(self.batch_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"投入 {b.id} {len(reqs):,} 件", flush=True)

    # ---- 結果の回収 ----
    def wait(self, batch_id: str):
        t0 = time.time()
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            rc = b.request_counts
            if b.processing_status == "ended":
                print(f"  {batch_id} 終了 成功 {rc.succeeded} 失敗 {rc.errored} 期限切れ {rc.expired} 取消 {rc.canceled} "
                      f"({(time.time() - t0) / 60:.1f} 分待った)", flush=True)
                return
            print(f"  {batch_id} 処理中 {rc.processing} 済み {rc.succeeded + rc.errored} ({(time.time() - t0) / 60:.1f} 分)", flush=True)
            time.sleep(self.a.poll)

    def collect(self, row: dict) -> dict:
        key_of = {}
        for k in row["keys"]:
            i, t, s = k.split("|")
            key_of[f"s{i}-{TPL_INDEX[t]}-{s}"] = {"key": k, "idx": int(i), "tpl": t, "sample": int(s)}
        cnt = {"ok": 0, "bad": 0, "err": 0, "chars": 0}
        fout = open(self.out, "a", encoding="utf-8")
        frej = open(self.rej_path, "a", encoding="utf-8")
        fus = open(self.usage_path, "a", encoding="utf-8")
        for res in self.client.messages.batches.results(row["batch_id"]):
            j = key_of.get(res.custom_id)
            if j is None:
                continue
            if res.result.type != "succeeded":
                cnt["err"] += 1           # 失敗・期限切れは記録せず、次に起動したときに送り直す
                continue
            msg = res.result.message
            u = {"key": j["key"], "model": msg.model, "input_tokens": msg.usage.input_tokens,
                 "output_tokens": msg.usage.output_tokens, "stop": msg.stop_reason}
            fus.write(json.dumps(u, ensure_ascii=False) + "\n")
            raw = "".join(b.text for b in msg.content if b.type == "text").strip()
            c = self.C[j["idx"]]
            title = guards.title_for(c)
            text, note, extra = None, None, []
            if msg.stop_reason == "refusal":
                note = "拒否"
            elif msg.stop_reason == "max_tokens":
                note = "途中で切れた"
            else:
                text, note = R.clean_output(guards.fix_kana_numerals(raw))
                if text is not None:
                    ctx = "\n".join(guards.context_for(self.C, j["idx"]))
                    ok, why, extra = guards.verify(text, c["text"] + "\n" + ctx, title,
                                                   allow_new_numbers=j["tpl"] in R.ALLOW_NEW_NUMBERS)
                    if not ok:
                        text, note = None, why
            if text is None:
                cnt["bad"] += 1
                frej.write(json.dumps({"key": j["key"], "reason": note, "extra": extra, "text": raw,
                                       "model": msg.model}, ensure_ascii=False) + "\n")
                continue
            if title and title not in text:
                text = f"{title}\n{text}"
            rec = {"text": text, "kind": f"spa_{j['tpl']}", "level": dict(R.TEMPLATES)[j["tpl"]], "key": j["key"],
                   "src_idx": j["idx"], "sample": j["sample"], "source": c.get("source", ""), "doc": c.get("doc", ""),
                   "title": title, "ver": 2, "corpus": Path(self.a.src).name, "model": msg.model, "effort": row.get("effort")}
            if extra:
                rec["new_numbers"] = extra
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cnt["ok"] += 1
            cnt["chars"] += len(text)
        for f in (fout, frej, fus):
            f.close()
        with open(self.batch_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"batch_id": row["batch_id"], "consumed": True, "at": time.strftime("%F %T"), **cnt},
                               ensure_ascii=False) + "\n")
        return cnt

    def drain(self):
        for row in self.open_batches():
            self.wait(row["batch_id"])
            cnt = self.collect(row)
            print(f"  回収 {row['batch_id']}: 採用 {cnt['ok']} 不採用 {cnt['bad']} 失敗 {cnt['err']} {cnt['chars']:,} 字", flush=True)


def main():
    ap = argparse.ArgumentParser(description="SPA の拡張を Claude の一括処理で作る")
    ap.add_argument("--src", required=True, help="元のチャンクの jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICE))
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--keys-file", default="", help="作る鍵 (チャンク番号|型|本数の番号) の一覧。samples_key.json の形も読む")
    ap.add_argument("--samples", type=int, default=1, help="本数の番号を sample-from から samples-1 まで作る")
    ap.add_argument("--sample-from", type=int, default=0)
    ap.add_argument("--templates", default="")
    ap.add_argument("--docs-exclude", default="", help="評価用の除外文書の一覧 (holdout_docs.txt。1 行に 1 文書)。その文書のチャンクは送らない")
    ap.add_argument("--include-tables", action="store_true")
    ap.add_argument("--min-chars", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rejects", type=int, default=2, help="同じ件がこの回数捨てられたら送り直さない")
    ap.add_argument("--max-tokens", type=int, default=12000, help="思考の分を含む出力の上限")
    ap.add_argument("--est-out", type=int, default=1200, help="実績が無いときの 1 件あたりの出力トークンの見込み")
    ap.add_argument("--max-usd", type=float, required=True, help="この出力先での積算と見込みの和の上限 (ドル)")
    ap.add_argument("--batch-size", type=int, default=10000)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--system-suffix", default="")
    ap.add_argument("--dry-run", action="store_true", help="件数と費用の見込みを出すだけ")
    ap.add_argument("--no-wait", action="store_true", help="投入だけして終わる (結果は次の起動で回収)")
    a = ap.parse_args()
    R.load_env()                             # 鍵 (ANTHROPIC_API_KEY) を .env に書いた場合のため (run_spa は import では読まない)

    chunks = R.load_chunks(a.src)
    wanted = make_jobs(chunks, a)            # 対象の誤り (除外一覧など) は、API を使う前に止める
    run = Runner(a, chunks)
    if not a.dry_run:
        run.drain()                          # 前回の残りを先に回収する
    jobs = [j for j in wanted if j["key"] not in run.done_keys()]
    pending = {k for r in run.open_batches() for k in r["keys"]}
    jobs = [j for j in jobs if j["key"] not in pending]
    spent = run.spent()
    est, n_in, n_out = run.estimate(jobs) if jobs else (0.0, 0, 0)
    print(f"{a.model} effort={a.effort}: 送る {len(jobs):,} 件、見込み 入力 {n_in:,} / 出力 {n_out:,} トークン "
          f"= ${est:.2f} (一括処理の価格)、この出力先の積算 ${spent:.2f}、上限 ${a.max_usd:.2f}", flush=True)
    if a.dry_run or not jobs:
        if a.dry_run and jobs:
            print("\n--- プロンプトの例 ---\n" + R.build_prompt(jobs[0]["tpl"], chunks, jobs[0]["idx"], jobs[0]["sample"])[:3000])
        return
    if spent + est > a.max_usd:
        sys.exit(f"見込み ${spent + est:.2f} が上限 ${a.max_usd:.2f} を超えるので送らない")
    run.submit(jobs)
    if a.no_wait:
        return
    run.drain()
    print(f"=== 完了 === この出力先の積算 ${run.spent():.2f}  出力 {run.out}", flush=True)


if __name__ == "__main__":
    main()
