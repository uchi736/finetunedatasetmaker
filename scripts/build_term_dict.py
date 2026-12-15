# -*- coding: utf-8 -*-
"""CPTコーパスから専門用語辞書を構築する（advancedrag_llmの抽出エンジンを流用）。

C:/work/RAG/advancedrag_llm の TermExtractor（LangGraphベースのLLM用語抽出:
Stage1候補抽出→2選別→2.5自己反省→3定義生成→4類義語検出）をそのまま使い、
入力をCPTコーパスのテキスト(.txt)に向ける。DB/ベクタストアは使わず
(pg_url=None, vector_store=None) LLMのみで抽出してJSON出力する。

使い方:
  python scripts/build_term_dict.py --input <dir of .txt> --output <out.json> [--limit N] [--no-stage25]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# 用語抽出の部品(advancedrag_llm)の置き場。2026-11-08 に Windows の C:/work/RAG/advancedrag_llm から研究環境へ移した
# 既定はリポジトリの 2 つ上の rag/advancedrag_llm。環境変数 RAG_ROOT で差し替え可
RAG_ROOT = Path(os.getenv("RAG_ROOT", str(Path(__file__).resolve().parents[3] / "rag" / "advancedrag_llm")))
load_dotenv(RAG_ROOT / ".env")
os.environ["LLM_PROVIDER"] = "vllm"  # gemma(vLLM)で抽出
sys.path.insert(0, str(RAG_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from langchain_openai import ChatOpenAI  # noqa: E402
from src.rag.config import Config  # noqa: E402
from src.rag.term_extraction import TermExtractor  # noqa: E402


def make_callback():
    def cb(event_type: str, data: dict):
        st = data.get("stage", "")
        if event_type == "stage_start":
            print(f"\n[{st}] 開始...", flush=True)
        elif event_type == "stage_complete":
            print(f"[{st}] 完了 - {data.get('count', 0)}件", flush=True)
        elif event_type == "stage25_iteration":
            print(f"  [Iter {data.get('iteration')}] conf={data.get('confidence', 0):.2f} "
                  f"+{data.get('added', 0)}/-{data.get('removed', 0)}", flush=True)
        elif event_type in ("info", "warning", "error"):
            print(f"  {event_type.upper()}: {data.get('message', '')}", flush=True)
    return cb


async def run(input_dir: Path, output_json: Path, limit: int, no_stage25: bool) -> None:
    config = Config()
    config.llm_provider = "vllm"
    config.max_concurrent_llm_calls = 4  # gemma4 への構造化出力の要求は同時 4 本まで（ライブラリの既定は 20）
    config.enable_stage25_refinement = not no_stage25

    ep = (config.vllm_endpoint or os.getenv("VLLM_ENDPOINT", "")).rstrip("/")
    if not ep.endswith("/v1"):
        ep += "/v1"
    # gemmaのcontextは16384。Stage2.5の反省プロンプトは入力が大きくなるため、
    # 出力上限を抑えて input+output<=16384 を確保（400エラー回避）。
    max_out = int(os.getenv("TERM_MAX_OUTPUT_TOKENS", "3072"))
    # timeout必須: gemmaの接続揺らぎでリクエストが無限待ち→パイプライン全体ハングを防ぐ。
    # max_retriesは控えめ（暴走リスク回避のハードニング方針）にしつつ瞬断は吸収。
    llm = ChatOpenAI(
        base_url=ep, api_key=config.vllm_api_key or "EMPTY",
        model=config.vllm_model or os.getenv("VLLM_MODEL", ""),
        temperature=0.0, max_tokens=max_out,
        timeout=180, max_retries=2,
    )
    print(f"LLM: vLLM {config.vllm_model} @ {ep}  / Stage2.5={'ON' if not no_stage25 else 'OFF'}")

    extractor = TermExtractor(
        config=config, llm=llm, embeddings=None, vector_store=None,
        pg_url=None, jargon_table_name="jargon_dictionary",
    )
    extractor.ui_callback = make_callback()

    files = sorted(input_dir.glob("*.txt"))
    if limit:
        files = files[:limit]
    total_chars = sum(len(f.read_text(encoding="utf-8")) for f in files)
    print(f"入力: {len(files)}ファイル / {total_chars:,}字")

    t0 = time.time()
    result = await extractor.extract_from_documents(files, output_dir=output_json.parent)
    terms = result.get("terms", [])
    dt = time.time() - t0

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"terms": terms}, f, ensure_ascii=False, indent=2)

    print(f"\n=== 完了 ===  用語{len(terms)}件 / {dt:.1f}秒 ({dt/60:.1f}分)")
    print(f"出力: {output_json}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="入力ディレクトリ(.txt)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=0, help="先頭N件のみ（試験用）")
    ap.add_argument("--no-stage25", action="store_true")
    args = ap.parse_args()
    asyncio.run(run(Path(args.input), Path(args.output), args.limit, args.no_stage25))


if __name__ == "__main__":
    main()
