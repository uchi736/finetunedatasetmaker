# -*- coding: utf-8 -*-
"""SPA (Scaling Prompt-engineered Augmentation) ドライバ。第 2 版 (2026-11-12)。

arXiv:2603.22213 の 7 種類のプロンプトで原文チャンクを繰り返し書き換え、合成文を作る。
SPA の中心的な知見は「量を増やすほど良くなる」なので、--samples で 1 チャンクあたりの本数を上げる。

7 種類 (プロンプトは prompts.py の spa2_<型>):
  水準 1 概念学習   : key_concepts, mind_map
  水準 2 批判的思考 : implications, qa_ct
  水準 3 生成的学習 : case_study, discussion, teacher_style

第 1 版 (出力 spa.jsonl) からの変更点:
  - 文書名をプロンプトに渡し、合成文に文書名が無ければ 1 行目に補う
  - 問答を論文の QA-ct (理由・比較・仮定の問い) に差し替え (第 1 版は汎用の問答プロンプトの流用だった)
  - 評価用に取り置いたチャンクを対象から外す (guards.heldout_indices)
  - 表のチャンクを対象から外す (--include-tables で戻せる)
  - 合成文の数値と条番号を原文と機械照合し、原文に無いものがあれば捨てる (--no-verify で止められる)
  - 2 本目以降は重点を置く部分を変える (同じプロンプトの繰り返しで似た文になるのを避ける)
  - 条や表の途中から始まるチャンクには、前のチャンクから主文と直前の部分を渡す
    (禁止の表が「使用できる」に反転していたため。guards.context_block)
  - 出力は spa_v2.jsonl (第 1 版と鍵が重なるため別ファイル)

実行の作り (第 1 版と同じ):
  - セマフォは個々の LLM 呼び出し単位、全件を 1 つの gather に流す
  - 1 件ごとに追記保存し、再開できる (key = チャンク番号|型|本数の番号)

使い方:
  python scripts/augment/run_spa.py --docs 03_boiler_kouzou --samples 3 --out /tmp/trial.jsonl   # 1 文書で試す
  python scripts/augment/run_spa.py --samples 1 --conc 8                                       # 全チャンク×7 種×1
  python scripts/augment/run_spa.py --docs 03_boiler_kouzou,04_atsuyoki_kouzou --samples 30    # 対象を絞って深く
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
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

# 見出しで分け直したコーパス (corpus_v2.jsonl、2026-11-13) があればそれを使う。--src で指定もできる
_D = ROOT / "data" / "output" / "domain_cpt_corpus"
SRC = _D / "corpus_v2.jsonl" if (_D / "corpus_v2.jsonl").exists() else _D / "corpus_clean.jsonl"
OUT = ROOT / "data" / "output" / "domain_cpt_corpus" / "spa_v2.jsonl"

# SPA の 7 種類 (3 水準)。プロンプトの鍵は "spa2_" + 名前
TEMPLATES = [
    ("key_concepts", "L1"), ("mind_map", "L1"),
    ("implications", "L2"), ("qa_ct", "L2"),
    ("case_study", "L3"), ("discussion", "L3"), ("teacher_style", "L3"),
]
# 設例の値を置くことを認める型 (原文に無い数値があっても捨てず、記録だけする)
ALLOW_NEW_NUMBERS = {"qa_ct"}

SYS = ("あなたはボイラ・火力発電・圧力容器・材料・溶接・環境装置の技術文書および"
       "関連法令を扱う専門家です。提供された文章に厳密に基づいて、正確な日本語で記述します。"
       "文章に書かれていない事実・数値・固有名を追加してはいけません。"
       "前置き・挨拶・メタ的な断り書き（「ご提示いただいた文章では」「以下に示します」等）を書かず、"
       "求められた本文のみを出力します。")

# 拒否・メタ発話の扱い（監査で要約に47件のメタ発話と拒否文1件が混入していたため）
#   方針: 真の拒否は破棄、軽微な前置き（「以下に〜を整理する。」等）は除去して本文を残す。
#   ※ 当初は前置きで始まる出力を丸ごと破棄していたが、mind_map/implications は
#     構造を示すため「以下に」で始まりやすく、全件が捨てられてしまった。
REFUSAL = ("要約を作成することができません", "生成できません", "作成できません",
           "情報がありません", "お答えできません", "判断できません")
# 前置き文の除去パターン。2種類:
#   (1) 定型語で始まる短い前置き（「承知しました。」等）
#   (2) 「提示された/ご提示/based-on系」で始まり「〜します。/論じます。」等で終わる
#       説明前置き文全体（長さ不問。「ご提示いただいた文章に基づき、…以下の通り論じます。」が
#       40字制限をすり抜けた反省から、文末動詞で判定する）
META_LEAD = re.compile(
    r"^(?:"
    r"(?:承知|了解)[^。\n]{0,20}[。：:]\s*"
    r"|(?:提示され|ご提示|提供された|与えられた文章|以下の文章|上記の文章|この文章)"
    r"[^。\n]*?(?:します|論じます|示します|説明します|解説します|整理します|まとめます|記述します)"
    r"[。：:]\s*"
    r"|(?:以下|それでは|では)[にでは、]{0,2}[^。\n]{0,60}(?:します|論じます|示します|説明します|解説します|整理します|まとめます|記述します)[。：:]\s*"
    r")+"
)
# 前置き除去後もなおメタ記述で始まる＝本文が丸ごとメタ（「提示されたテキストには識別番号と
# 思われる文字列が含まれています」型の無内容要約）→ 破棄する
META_BODY = ("提示され", "ご提示", "提供された", "与えられた文章")


def clean_output(text: str) -> tuple[str | None, str | None]:
    """(採用テキスト, 破棄理由) を返す。前置きは除去して本文を残す。"""
    t = text.strip()
    for w in REFUSAL:
        if w in t:
            return None, f"拒否({w})"
    t2 = META_LEAD.sub("", t, count=1).strip()
    if t2.startswith(META_BODY):
        return None, "本文がメタ記述"
    if len(t2) < 80:
        return None, "短すぎる"
    return t2, ("前置き除去" if t2 != t else None)


def build_prompt(tpl: str, chunks: list[dict], idx: int, sample: int) -> str:
    """型・チャンク・本数の番号からプロンプトを組み立てる。"""
    chunk = chunks[idx]
    from prompts import get_user_prompt
    title = guards.title_for(chunk)
    reg = guards.is_regulation(chunk)
    cite = (f"条・項・別表を挙げるときは、初出で「{title}第○条」のように文書名を付けること" if reg
            else "図・表・節を挙げるときは、どの文書のものかが分かるように書くこと")
    focus = guards.focus_for(chunk["text"], reg, sample)
    focus_block = ("\n## 重点\n文章全体を踏まえたうえで、次の部分を中心に書くこと。他の部分は関係する範囲で触れればよい。\n"
                   f"{focus}\n" if focus else "")
    return get_user_prompt(f"spa2_{tpl}", title=title, cite_rule=cite,
                           context_block=guards.context_block(chunks, idx),
                           focus_block=focus_block, text=chunk["text"])


def select_chunks(chunks: list[dict], args) -> tuple[list[int], dict]:
    """対象にするチャンクの番号と、外した数の内訳。"""
    held = set() if args.include_heldout else guards.heldout_indices(chunks, args.heldout or None)
    docs = {d.strip() for d in args.docs.split(",") if d.strip()}
    only = {int(x) for x in args.idx.split(",") if x.strip()}
    keep, skipped = [], {"取り置き": 0, "表": 0, "附則": 0, "参考文献": 0, "対象外の文書": 0, "短い": 0}
    for i, c in enumerate(chunks):
        reason = None if args.include_tables else guards.skip_reason(c)
        if (docs and c.get("doc") not in docs) or (only and i not in only):
            skipped["対象外の文書"] += 1
        elif i in held:
            skipped["取り置き"] += 1
        elif args.min_chars and len(c.get("text", "").split("\n", 1)[-1]) < args.min_chars:
            skipped["短い"] += 1        # 見出しと 1 行だけのチャンク (改正の記録など) は書き換える中身が無い
        elif reason:
            skipped[reason] += 1
        else:
            keep.append(i)
    if args.limit:
        keep = keep[: args.limit]
    return keep, skipped


async def main_async(args):
    from llm_factory import create_openai_client, get_model_name

    out_path = Path(args.out) if args.out else OUT
    src = Path(args.src) if args.src else SRC
    print(f"元のコーパス: {src.name}", flush=True)
    chunks = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    keep, skipped = select_chunks(chunks, args)
    names = [t for t, _ in TEMPLATES]
    if args.templates:
        want = {x.strip() for x in args.templates.split(",")}
        names = [n for n in names if n in want]
    lv = dict(TEMPLATES)

    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line).get("key"))
            except Exception:
                pass

    # 何度作り直しても捨てられる件を、巡のたびにやり直さない (11/28: 不採用 22,171 件のうち 14,133 件が同じ件のやり直しだった)
    given_up = set()
    rej_path = Path(str(out_path) + ".rejected")
    if args.max_rejects and rej_path.exists():
        n_rej: dict[str, int] = {}
        for line in open(rej_path, encoding="utf-8"):
            try:
                k = json.loads(line).get("key")
                n_rej[k] = n_rej.get(k, 0) + 1
            except Exception:
                pass
        given_up = {k for k, n in n_rej.items() if n >= args.max_rejects and k not in done}
    jobs = []
    for i in keep:
        for n in names:
            for s in range(args.samples):
                key = f"{i}|{n}|{s}"
                if key not in done and key not in given_up:
                    jobs.append({"key": key, "idx": i, "tpl": n, "sample": s})
    print(f"全 {len(chunks):,} チャンク → 対象 {len(keep):,} (外した数 {skipped})", flush=True)
    print(f"対象 {len(keep):,} × 型 {len(names)} × 本数 {args.samples} = {len(jobs):,} 件 "
          f"(済み {len(done):,}、{args.max_rejects} 回捨てられてやり直さない件 {len(given_up):,}) 並列 {args.conc}", flush=True)
    if args.dry_run or not jobs:
        if args.dry_run and jobs:
            print("\n--- プロンプトの例 ---\n" + build_prompt(jobs[-1]["tpl"], chunks, jobs[-1]["idx"], jobs[-1]["sample"])[:2600])
        return

    client = create_openai_client(async_mode=True)
    # 既定の 300 秒だとサーバーが詰まったとき全体が止まって見える。短く切って流す。
    client = client.with_options(timeout=float(os.getenv("SPA_TIMEOUT", "120")), max_retries=1)
    model = get_model_name()
    sem = asyncio.Semaphore(args.conc)       # 呼び出し単位
    lock = asyncio.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fout = open(out_path, "a", encoding="utf-8")
    rej = open(str(out_path) + ".rejected", "a", encoding="utf-8")   # 捨てた合成文と理由 (後で照合の精度を見るため)
    cnt = {"ok": 0, "bad": 0, "err": 0, "chars": 0, "title_added": 0, "out_tokens": 0}
    # 生成役を替えて比べるための指定 (既定では何も足さない)。system_suffix は推論の強さの指定などに使う
    system = SYS + ("\n" + args.system_suffix if args.system_suffix else "")
    sampling = {}
    if args.top_p is not None:
        sampling["top_p"] = args.top_p
    if args.top_k is not None:
        sampling.setdefault("extra_body", {})["top_k"] = args.top_k
    if args.thinking:
        # gemma4 の思考。常駐の配信には思考の分離が無いので、特殊トークンを残して出力させ、こちらで思考の部分を外す
        sampling.setdefault("extra_body", {}).update(
            {"chat_template_kwargs": {"enable_thinking": True}, "skip_special_tokens": False})
    if args.extra_body:
        # 配信側に渡す追加の指定 (例: Qwen の思考を止める {"chat_template_kwargs": {"enable_thinking": false}})
        sampling.setdefault("extra_body", {}).update(json.loads(args.extra_body))
    bad_by: dict[str, int] = {}
    t0 = time.time()

    async def work(j: dict):
        c = chunks[j["idx"]]
        title = guards.title_for(c)
        try:
            prompt = build_prompt(j["tpl"], chunks, j["idx"], j["sample"])
        except Exception as e:
            cnt["err"] += 1
            if cnt["err"] <= 3:
                print(f"  プロンプト構築失敗 {j['tpl']}: {e}", flush=True)
            return
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": prompt}],
                    temperature=args.temp, max_tokens=args.max_tokens, **sampling,
                )
                text = (r.choices[0].message.content or "").strip()
                if args.thinking:
                    if "<|channel>" in text and "<channel|>" not in text:
                        text = ""                                  # 思考の途中で切れた
                    text = re.sub(r"<\|channel>.*?<channel\|>", "", text, flags=re.S)
                    text = re.sub(r"<[a-z_]*\|>|<\|[a-z_]*>|<end_of_turn>|<eos>", "", text).strip()
                if r.usage:
                    cnt["out_tokens"] += r.usage.completion_tokens or 0
                truncated = r.choices[0].finish_reason == "length"
            except Exception as e:
                cnt["err"] += 1
                if cnt["err"] <= 5:
                    print(f"  ERR {type(e).__name__}: {str(e)[:80]}", flush=True)
                return
        raw = text
        text, note = clean_output(guards.fix_kana_numerals(text))
        extra = []
        if text is not None and truncated:
            text, note = None, "途中で切れた"
        if text is not None and not args.no_verify:
            ctx = "\n".join(guards.context_for(chunks, j["idx"]))     # 直前の文脈にある数値と条番号は認める
            ok, why, extra = guards.verify(text, c["text"] + "\n" + ctx, title,
                                           allow_new_numbers=j["tpl"] in ALLOW_NEW_NUMBERS)
            if not ok:
                text, note = None, why
        if text is None:
            cnt["bad"] += 1
            bad_by[note] = bad_by.get(note, 0) + 1
            async with lock:
                rej.write(json.dumps({"key": j["key"], "reason": note, "extra": extra, "text": raw},
                                     ensure_ascii=False) + "\n")
                rej.flush()
            return
        if title and title not in text:            # 文書名が抜けた合成文には 1 行目に補う
            text = f"{title}\n{text}"
            cnt["title_added"] += 1
        rec = {"text": text, "kind": f"spa_{j['tpl']}", "level": lv[j["tpl"]], "key": j["key"],
               "src_idx": j["idx"], "sample": j["sample"], "source": c.get("source", ""),
               "doc": c.get("doc", ""), "title": title, "ver": 2, "corpus": src.name, "model": model}
        if extra:
            rec["new_numbers"] = extra             # 設例に置いた値 (qa_ct だけ)
        async with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            cnt["ok"] += 1
            cnt["chars"] += len(text)
            if cnt["ok"] % 50 == 0:
                el = time.time() - t0
                rate = cnt["ok"] / max(el, 1e-9)
                print(f"  [{cnt['ok']}/{len(jobs)}] {rate*60:.0f}件/分 "
                      f"{cnt['chars']/max(el,1e-9):.0f}字/s 不採用{cnt['bad']} エラー{cnt['err']} "
                      f"経過{el/60:.1f}分 残り{(len(jobs)-cnt['ok'])/max(rate,1e-9)/60:.0f}分", flush=True)

    await asyncio.gather(*[work(j) for j in jobs])   # 単一の gather
    fout.close()
    rej.close()
    el = time.time() - t0
    print(f"\n=== 完了 === 採用 {cnt['ok']:,} / 不採用 {cnt['bad']} {bad_by} / エラー {cnt['err']} / "
          f"文書名を補った {cnt['title_added']} / {cnt['chars']:,}字 / {el/60:.1f}分 / "
          f"出力 {cnt['out_tokens']:,} トークン ({cnt['out_tokens']/max(el,1e-9):.0f} トークン/秒、推論の分を含む)", flush=True)
    print(f"出力: {out_path}\n不採用の記録: {out_path}.rejected", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1, help="1 つの型あたりの本数 (2 本目以降は重点を変える)")
    ap.add_argument("--docs", default="", help="対象の文書 (corpus_clean.jsonl の doc) をカンマ区切りで。空なら全文書")
    ap.add_argument("--idx", default="", help="対象のチャンク番号をカンマ区切りで (試験用)")
    ap.add_argument("--limit", type=int, default=0, help="対象の先頭 N チャンクだけ (試験用)")
    ap.add_argument("--templates", default="", help="型をカンマ区切りで一部だけ実行")
    ap.add_argument("--out", default="", help="出力先 (既定は data/output/domain_cpt_corpus/spa_v2.jsonl)")
    ap.add_argument("--heldout", default="", help="評価用に取り置いたチャンクの jsonl (既定は guards.DEFAULT_HELDOUT)")
    ap.add_argument("--include-heldout", action="store_true", help="取り置きのチャンクも対象にする")
    ap.add_argument("--src", default="", help="元のコーパス (既定は corpus_v2.jsonl、無ければ corpus_clean.jsonl)")
    ap.add_argument("--max-rejects", type=int, default=0, help="同じ件がこの回数捨てられたら、それ以上やり直さない (0 は回数を限らない)")
    ap.add_argument("--min-chars", type=int, default=0, help="本文 (見出しの行を除く) がこれより短いチャンクは対象から外す")
    ap.add_argument("--include-tables", action="store_true", help="表・附則・参考文献のチャンクも対象にする")
    ap.add_argument("--no-verify", action="store_true", help="数値と条番号の機械照合をしない")
    ap.add_argument("--dry-run", action="store_true", help="対象の数とプロンプトの例を出すだけ")
    ap.add_argument("--conc", type=int, default=int(os.getenv("LLM_MAX_CONCURRENT", "8")))
    ap.add_argument("--temp", type=float, default=0.8, help="同じ型の複数本を変えるため 0.8")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--system-suffix", default="", help="システムプロンプトの末尾に足す行 (例: Reasoning strength: high)")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--extra-body", default="", help='配信側に渡す追加の指定 (JSON)。例: \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    ap.add_argument("--thinking", action="store_true", help="gemma4 の思考を有効にする (思考の部分は出力から外す)")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
