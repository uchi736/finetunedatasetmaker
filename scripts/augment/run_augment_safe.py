# -*- coding: utf-8 -*-
"""拡張パイプライン（QA/言い換え/要約）の安全ドライバ。

batch_pipeline標準のLLM拡張は「全チャンク完了後に一括チェックポイント」のため、
長時間ジョブが途中で停滞すると全ロスになる。過去にgemma(研究環境の vLLM)で暴走・
停滞インシデントがあったため、本ドライバは:
  - インクリメンタル保存（1バッチごとにflush・追記）→ 完全に再開可能
  - 並列度を絞る（LLM_MAX_CONCURRENT、既定4）→ 単一GPUホストの過負荷回避
  - バッチごとに進捗・レイテンシをstdout出力 → 監視で停滞を即検知
  - DataAugmenter（拡張パイプライン本体）をそのまま利用

入力 : data/output/domain_cpt_corpus/corpus_clean.jsonl（文境界チャンク）
出力 : data/output/domain_cpt_corpus/augmented.jsonl
        （original/qa/summary/paraphrase を {"text","kind","src_idx","source"} で追記）

使い方: python scripts/augment/run_augment_safe.py [--methods qa,summary,paraphrase]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT / "scripts"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
logging.disable(logging.WARNING)

from extract.datasetmaker import DataAugmenter  # noqa: E402

SRC = ROOT / "data" / "output" / "domain_cpt_corpus" / "corpus_clean.jsonl"
OUT = ROOT / "data" / "output" / "domain_cpt_corpus" / "augmented.jsonl"


def load_done(path: Path) -> set[int]:
    """既出力から完了済み src_idx を回収（再開用）。"""
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("kind") == "original":
                    done.add(r["src_idx"])
            except Exception:
                continue
    return done


async def main_async(methods: list[str], conc: int) -> None:
    aug = DataAugmenter()
    if not aug.async_client:
        print("ERROR: LLMクライアント未初期化（.env確認）"); return

    chunks = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    done = load_done(OUT)
    todo = [(i, c) for i, c in enumerate(chunks) if i not in done]
    print(f"全{len(chunks)}チャンク / 完了済{len(done)} / 残り{len(todo)} / 並列{conc} / 手法{methods}")
    sys.stdout.flush()

    sem = asyncio.Semaphore(conc)
    fout = open(OUT, "a", encoding="utf-8")
    lock = asyncio.Lock()
    t_start = time.time()
    counter = {"n": 0, "qa": 0, "sm": 0, "pp": 0, "err": 0}

    async def process(idx: int, rec: dict):
        text = rec["text"]
        out_recs = [{"text": text, "kind": "original", "src_idx": idx, "source": rec.get("source", "")}]
        async with sem:
            t0 = time.time()
            try:
                if "qa" in methods:
                    qa = await aug.generate_qa_async(text)
                    if isinstance(qa, dict) and qa.get("question") and qa.get("answer"):
                        out_recs.append({"text": f"質問: {qa['question']}\n回答: {qa['answer']}",
                                         "kind": "qa", "src_idx": idx, "source": rec.get("source", "")})
                        counter["qa"] += 1
                if "summary" in methods:
                    sm = await aug.generate_summary_async(text)
                    if sm:
                        out_recs.append({"text": sm, "kind": "summary", "src_idx": idx, "source": rec.get("source", "")})
                        counter["sm"] += 1
                if "paraphrase" in methods:
                    pp = await aug.generate_paraphrase_async(text)
                    if pp:
                        out_recs.append({"text": pp, "kind": "paraphrase", "src_idx": idx, "source": rec.get("source", "")})
                        counter["pp"] += 1
            except Exception as e:  # noqa
                counter["err"] += 1
                print(f"  ERR src_idx={idx}: {type(e).__name__} {e}"); sys.stdout.flush()
            dt = time.time() - t0
        async with lock:
            for r in out_recs:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            counter["n"] += 1
            if counter["n"] % 20 == 0 or dt > 60:
                el = time.time() - t_start
                rate = counter["n"] / max(el, 1)
                eta = (len(todo) - counter["n"]) / max(rate, 1e-6) / 60
                print(f"[{counter['n']}/{len(todo)}] qa{counter['qa']} sm{counter['sm']} pp{counter['pp']} "
                      f"err{counter['err']} | 直近{dt:.0f}s | 経過{el/60:.1f}分 ETA{eta:.0f}分")
                sys.stdout.flush()

    # バッチで投入（停滞検知しやすく、過負荷も防ぐ）
    B = conc * 3
    for i in range(0, len(todo), B):
        batch = todo[i:i + B]
        await asyncio.gather(*[process(idx, rec) for idx, rec in batch])
    fout.close()
    el = time.time() - t_start
    print(f"\n=== 拡張完了 ===  処理{counter['n']} / QA{counter['qa']} 要約{counter['sm']} "
          f"言換{counter['pp']} 失敗{counter['err']} / {el/60:.1f}分")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="qa,summary,paraphrase")
    ap.add_argument("--conc", type=int, default=int(os.getenv("LLM_MAX_CONCURRENT", "4")))
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    asyncio.run(main_async(methods, args.conc))


if __name__ == "__main__":
    main()
