#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""リプレイ用のデータを、必要な量だけ順に読み出して手元に保存する (2026-11-21)。

公開のデータを全部は取得しない。入力ごとに決めたトークン数に達したら読み出しを止める (Hugging Face datasets の
streaming)。順に読むと先頭のファイルに偏るので、読みながら混ぜる (shuffle_buffer)。保存したものを
build_training_corpus.py のリプレイの層の入力にする (組み立てのたびに読み直さないので、結果が再現できる)。

  peek  : 各入力の先頭の数件の項目名と中身を表示する (text_field・messages_field を決めるため)
  fetch : 設定どおりに読み出して <out_dir>/<name>.jsonl と manifest.json を書く

  HF_TOKEN=... python3 scripts/corpus/fetch_replay.py peek  --config configs/corpus/replay_nemotron.yaml
  HF_TOKEN=... python3 scripts/corpus/fetch_replay.py fetch --config configs/corpus/replay_nemotron.yaml

datasets が要る (cpt-pipeline-corpus:dev に入っている。cpt-pipeline-augment:dev の datasets は NumPy の版が合わず
読み込めない)。利用条件への同意が要るデータは、同意済みのアカウントの
トークンを環境変数 HF_TOKEN で渡す。トークンは表示しない・保存しない。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_training_corpus import Counter_, ROOT  # noqa: E402


def to_text(rec: dict, src: dict) -> str | None:
    """1 件を学習用の文章にする。会話形式 (messages_field) は役割ごとの行に直す"""
    if src.get("messages_field"):
        msgs = rec.get(src["messages_field"]) or []
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except Exception:
                return None
        label = src.get("role_labels") or {"system": "指示", "user": "質問", "assistant": "回答"}
        parts = []
        for m in msgs:
            role, content = m.get("role") or m.get("from"), m.get("content") or m.get("value")
            if content:
                parts.append(f"{label.get(role, role)}: {str(content).strip()}")
        return "\n".join(parts) or None
    fields = src.get("text_field", "text")
    fields = fields if isinstance(fields, list) else [fields]
    vals = [str(rec[f]).strip() for f in fields if rec.get(f)]
    return (src.get("joiner", "\n").join(vals)) or None


def open_stream(src: dict, seed: int):
    from datasets import load_dataset
    kw = dict(split=src.get("split", "train"), streaming=True)
    if src.get("data_files"):
        kw["data_files"] = src["data_files"]
    if os.environ.get("HF_TOKEN"):
        kw["token"] = os.environ["HF_TOKEN"]
    ds = load_dataset(src["dataset"], src.get("config"), **kw)
    buf = int(src.get("shuffle_buffer", 10000))
    return ds.shuffle(seed=seed, buffer_size=buf) if buf > 0 else ds


def keep(rec: dict, text: str, src: dict) -> bool:
    for k, allowed in (src.get("where") or {}).items():
        if rec.get(k) not in (allowed if isinstance(allowed, list) else [allowed]):
            return False
    n = len(text)
    return int(src.get("min_chars", 200)) <= n <= int(src.get("max_chars", 20000))


def cmd_peek(a):
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    for src in cfg["sources"]:
        print(f"== {src['name']}  ({src['dataset']} {src.get('config') or ''})")
        try:
            for i, rec in enumerate(open_stream({**src, "shuffle_buffer": 0}, 0)):
                if i >= a.n:
                    break
                print("  項目:", {k: (type(v).__name__, (str(v)[:80] + "…") if len(str(v)) > 80 else str(v)) for k, v in rec.items()})
        except Exception as e:
            print(f"  ! 読めない: {type(e).__name__}: {str(e)[:200]}")


def cmd_fetch(a):
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    counter = Counter_(cfg.get("tokenizer"))
    out = Path(cfg["out_dir"]) if os.path.isabs(cfg["out_dir"]) else ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    total = int(cfg["total_tokens"]); seed = int(cfg.get("seed", 42))
    tot_share = sum(float(s["share"]) for s in cfg["sources"])
    manifest = dict(name=cfg.get("name"), total_target=total, seed=seed, tokenizer=counter.mode, sources=[],
                    fetched_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    for src in cfg["sources"]:
        target = int(total * float(src["share"]) / tot_share)
        path = out / f"{src['name']}.jsonl"
        got = read = kept = 0
        if path.exists() and not a.overwrite:
            for line in open(path, encoding="utf-8"):
                got += json.loads(line)["n"]; kept += 1
            print(f"{src['name']}: 既にある ({kept:,} 件・{got / 1e4:,.0f} 万トークン)。作り直すなら --overwrite")
        else:
            t0 = time.time(); batch, metas = [], []
            with open(path, "w", encoding="utf-8") as fh:
                def flush():
                    nonlocal got, kept
                    for text, n in zip(batch, counter.count(batch)):
                        if got >= target:
                            break
                        fh.write(json.dumps({"text": text, "kind": "replay", "source": src["name"], "doc": src["dataset"],
                                             "rights": src.get("rights", "open_data"), "n": n}, ensure_ascii=False) + "\n")
                        got += n; kept += 1
                    batch.clear()
                for rec in open_stream(src, seed):
                    read += 1
                    text = to_text(rec, src)
                    if not text or not keep(rec, text, src):
                        continue
                    batch.append(text)
                    if len(batch) >= 500:
                        flush()
                        if got >= target:
                            break
                    if a.max_read and read >= a.max_read:
                        break
                flush()
            print(f"{src['name']}: {kept:,} 件・{got / 1e4:,.0f} 万トークン (目標 {target / 1e4:,.0f} 万、読んだ件数 {read:,}、{time.time() - t0:.0f} 秒)")
        manifest["sources"].append(dict(name=src["name"], dataset=src["dataset"], config=src.get("config"), split=src.get("split", "train"),
                                        target=target, tokens=got, records=kept, read=read, short=got < target * 0.99,
                                        shuffle_buffer=int(src.get("shuffle_buffer", 10000))))
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    short = [s["name"] for s in manifest["sources"] if s["short"]]
    if short:
        print(f"! 目標に届かなかった入力: {short}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("peek"); p.add_argument("--config", required=True); p.add_argument("-n", type=int, default=2); p.set_defaults(fn=cmd_peek)
    f = sub.add_parser("fetch"); f.add_argument("--config", required=True); f.add_argument("--overwrite", action="store_true")
    f.add_argument("--max-read", type=int, default=0, help="入力ごとに読む件数の上限 (試し用。0 は無制限)"); f.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(); a.fn(a)
    # datasets の streaming は、終了時の後片付けで落ちることがある (結果は書き出し済み)。出力を流してから即時に終了する
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)


if __name__ == "__main__":
    main()
