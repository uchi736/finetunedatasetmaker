# -*- coding: utf-8 -*-
"""SPA の拡張を Claude Code のエージェントに書かせるための、仕事の切り分けと回収 (2026-12-12)。

API を使わず、エージェント (サブエージェント) が仕事のファイルを読んで書き換えを書く。
プロンプトの中身 (型の決まり・共通の制約・社内の文書の扱い) は run_spa.py / prompts.py と同じ。
回収では run_spa.py と同じ検査 (前置きの除去・数値と条番号の照合・文書名の補い) をかける。

  # 仕事を作る: 対象のチャンク × 7 種 × 本数の番号 s を、1 つの仕事に K チャンクずつまとめる
  python3 scripts/augment/spa_agent_jobs.py make --run data/dummy_main_v3/aug/agent/pilot \
      --src data/dummy_main_v3/corpus_md_fig.jsonl --idx-from-keys data/dummy_main_v3/aug_check/samples_key.json --per-job 12
  python3 scripts/augment/spa_agent_jobs.py make --run data/dummy_main_v3/aug/agent/s0 --src ... \
      --docs-exclude data/dummy_main_v3/holdout_docs.txt --include-tables --min-chars 120 --sample 0 --per-job 10
  # 回収する (何度やってもよい。済んだ鍵は飛ばす)
  python3 scripts/augment/spa_agent_jobs.py collect --run data/dummy_main_v3/aug/agent/pilot --src ...
出力: <run>/jobs/job_NNNN.md (エージェントに渡す)、<run>/out/job_NNNN/<チャンク>_<s>.txt (エージェントが書く)、
      <run>/spa_agent.jsonl (採用)、.rejected (不採用)、<run>/missing.json (書かれていない鍵)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guards  # noqa: E402
import run_spa as R  # noqa: E402
from prompts import SPA2_PROMPTS  # noqa: E402

TPL_JA = dict(key_concepts="概念", mind_map="整理", implications="帰結", qa_ct="問答",
              case_study="設例", discussion="対話", teacher_style="解説")
SEP = "====="


def template_rules() -> tuple[dict[str, str], str]:
    """型ごとの決まり (共通の制約より前) と、共通の制約 (文書名などは各チャンクの見出しで示す) に分ける。"""
    heads, common = {}, None
    for t, _ in R.TEMPLATES:
        p = SPA2_PROMPTS[f"spa2_{t}"]
        head, _, tail = p.partition("\n## 共通の制約")
        heads[t] = head.strip()
        if common is None:
            tail = "## 共通の制約" + tail
            tail = tail.split("{context_block}")[0]
            common = tail.replace("この文章の文書名は「{title}」である。本文の冒頭近くで文書名に一度は触れること。{cite_rule}",
                                  "各チャンクの見出しに示す文書名に、本文の冒頭近くで一度は触れること。引用の決まりは各チャンクの見出しに示す")
    return heads, common.strip()


def job_header(name: str) -> str:
    heads, common = template_rules()
    lines = [f"# SPA の拡張の仕事 {name}", "",
             "## あなたの役割", R.SYS, "",
             "## やること",
             "この後に並ぶチャンク (架空の社内規定の文章) のそれぞれについて、指定された 7 つの型の文章を 1 本ずつ書く。",
             "型ごとの決まりと共通の制約を必ず守ること。出力は継続事前学習の学習データに使う。原文の事実を、言い回しを変えて正しく繰り返すことが目的であり、原文に無い事実・数値・定め・説明を 1 つでも混ぜるとモデルが誤った知識を覚える。",
             "1 本ごとに、その型の指示だけを受けたつもりで独立に書くこと。同じチャンクの別の型の文を使い回さない。後のチャンクほど手を抜くことの無いよう、最後まで同じ質で書くこと。",
             "", "## 書き出しの形",
             "チャンクを 1 つ書き終えるごとに、各チャンクの見出しにある「書き出し先」のファイルに Write ツールで書く (1 チャンク 1 ファイル)。中身は次の形で、7 本を続けて書く。",
             "```", f"{SEP} <鍵>", "<本文>", f"{SEP} <次の鍵>", "<本文>", "```",
             f"鍵は見出しの一覧のとおり (例: 「{SEP} 32|key_concepts|0」)。本文には見出しの行・前置き・断り書き・型の名前を書かない。本文の中に「{SEP}」を書かない。",
             "全部書き終えたら、書き出し先のファイルが全チャンク分あることを確かめ、書いたファイルの数だけを 1 行で返すこと。ほかのファイルは読まない・変えない。",
             "", "## 型ごとの決まり"]
    for t, _ in R.TEMPLATES:
        lines += ["", f"### {t} ({TPL_JA[t]})", heads[t]]
    lines += ["", common, ""]
    return "\n".join(lines)


def chunk_block(C: list[dict], idx: int, sample: int, keys: list[str], out_file: str) -> str:
    c = C[idx]
    title = guards.title_for(c)
    reg = guards.is_regulation(c)
    cite = (f"条・項・別表を挙げるときは、初出で「{title}第○条」のように文書名を付けること" if reg
            else "図・表・節を挙げるときは、どの文書のものかが分かるように書くこと")
    focus = guards.focus_for(c["text"], reg, sample)
    lines = ["", "---", "", f"## チャンク {idx} (文書名: {title})", "",
             f"- 書き出し先: {out_file}",
             "- 鍵: " + "、".join(keys),
             f"- 引用の決まり: {cite}"]
    ctx = guards.context_block(C, idx).strip()
    if ctx:
        lines += ["", ctx]
    if focus:
        lines += ["", "### 重点", "文章全体を踏まえたうえで、次の部分を中心に書くこと。他の部分は関係する範囲で触れればよい。", focus]
    lines += ["", f"### 文章 (文書名: {title})", c["text"].strip()]
    return "\n".join(lines)


def cmd_make(a):
    C = R.load_chunks(a.src)
    run = Path(a.run)
    if a.idx_from_keys:
        raw = json.load(open(a.idx_from_keys, encoding="utf-8"))
        keys = [v["key"] for v in raw.values()] if isinstance(raw, dict) else raw
        idxs = sorted({int(k.split("|")[0]) for k in keys})
        if a.docs_exclude:                       # 抜き取りの鍵でも、評価用の除外文書のチャンクは仕事にしない
            held = R.excluded_docs(C, a.docs_exclude)
            n0 = len(idxs)
            idxs = [i for i in idxs if C[i].get("doc") not in held]
            print(f"評価用の除外文書のチャンクを外した: {n0 - len(idxs):,} チャンク")
    else:
        # 除外は select_chunks で文書ごとに直接行う (除外後の文書の一覧を渡すと、一覧が空のとき全文書が対象になった)
        ns = argparse.Namespace(include_heldout=True, heldout=None, docs="", docs_exclude=a.docs_exclude, idx="",
                                min_chars=a.min_chars, include_tables=a.include_tables, limit=a.limit)
        idxs, skipped = R.select_chunks(C, ns)
        print(f"対象 {len(idxs):,} チャンク (外した数 {skipped})")
    (run / "jobs").mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(run / "spa_agent.jsonl")}
    todo = []
    for i in idxs:
        ks = [f"{i}|{t}|{a.sample}" for t, _ in R.TEMPLATES]
        if not all(k in done for k in ks):
            todo.append((i, ks))
    start = len(list((run / "jobs").glob("job_*.md")))
    n_job = 0
    for j in range(0, len(todo), a.per_job):
        name = f"job_{start + n_job + 1:04d}"
        part = todo[j:j + a.per_job]
        body = [job_header(name)]
        for i, ks in part:
            out_file = str((run / "out" / name / f"{i}_{a.sample}.txt").resolve())
            if a.host_root:                      # コンテナの中で作るときは、エージェントが使うホストの絶対パスに直す
                out_file = out_file.replace(str(Path.cwd().resolve()), a.host_root.rstrip("/"), 1)
            body.append(chunk_block(C, i, a.sample, ks, out_file))
        (run / "jobs" / f"{name}.md").write_text("\n".join(body) + "\n", encoding="utf-8")
        (run / "out" / name).mkdir(parents=True, exist_ok=True)
        n_job += 1
    print(f"仕事 {n_job} 個 (1 つに {a.per_job} チャンク、計 {len(todo)} チャンク × 7 種) → {run / 'jobs'}")


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def parse_out(p: Path) -> dict[str, str]:
    txt = p.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(rf"^{SEP}\s*(\d+\|[a-z_]+\|\d+)\s*\n(.*?)(?=^{SEP}\s*\d+\|[a-z_]+\|\d+\s*$|\Z)", txt, re.S | re.M):
        out[m.group(1)] = m.group(2).strip()
    return out


def cmd_collect(a):
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    run = Path(a.run)
    acc_p, rej_p = run / "spa_agent.jsonl", run / "spa_agent.jsonl.rejected"
    done = {r["key"] for r in read_jsonl(acc_p)}
    seen_rej = {(r["key"], r.get("file")) for r in read_jsonl(rej_p)}
    want = {}
    for jf in sorted((run / "jobs").glob("job_*.md")):
        for m in re.finditer(r"^- 鍵: (.+)$", jf.read_text(encoding="utf-8"), re.M):
            for k in m.group(1).split("、"):
                want[k.strip()] = jf.stem
    cnt = {"採用": 0, "不採用": 0, "字数": 0}
    reasons: dict[str, int] = {}
    fa, fr = open(acc_p, "a", encoding="utf-8"), open(rej_p, "a", encoding="utf-8")
    for p in sorted((run / "out").glob("job_*/*.txt")):
        for k, raw in parse_out(p).items():
            if k in done or k not in want or (k, str(p)) in seen_rej:
                continue
            i, tpl, s = k.split("|"); i = int(i); s = int(s)
            c = C[i]; title = guards.title_for(c)
            text, note = R.clean_output(guards.fix_kana_numerals(raw))
            extra = []
            if text is not None:
                ctx = "\n".join(guards.context_for(C, i))
                ok, why, extra = guards.verify(text, c["text"] + "\n" + ctx, title, allow_new_numbers=tpl in R.ALLOW_NEW_NUMBERS)
                if not ok:
                    text, note = None, why
            if text is None:
                fr.write(json.dumps({"key": k, "reason": note, "extra": extra, "text": raw, "file": str(p)}, ensure_ascii=False) + "\n")
                cnt["不採用"] += 1; reasons[note] = reasons.get(note, 0) + 1
                continue
            if title and title not in text:
                text = f"{title}\n{text}"
            rec = {"text": text, "kind": f"spa_{tpl}", "level": dict(R.TEMPLATES)[tpl], "key": k, "src_idx": i, "sample": s,
                   "source": c.get("source", ""), "doc": c.get("doc", ""), "title": title, "ver": 2,
                   "corpus": Path(a.src).name, "model": a.model, "made_by": "claude-code-agent", "job": want[k]}
            if extra:
                rec["new_numbers"] = extra
            fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done.add(k); cnt["採用"] += 1; cnt["字数"] += len(text)
    fa.close(); fr.close()
    missing = sorted(k for k in want if k not in done)
    json.dump(missing, open(run / "missing.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    total = len(read_jsonl(acc_p))
    print(json.dumps({"今回": cnt, "不採用の理由": reasons, "採用の累計": total, "鍵の数": len(want),
                      "まだ無い鍵": len(missing)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--run", required=True); m.add_argument("--src", required=True)
    m.add_argument("--idx-from-keys", default="")
    m.add_argument("--docs-exclude", default="", help="評価用の除外文書の一覧 (1 行に 1 文書)。その文書のチャンクは仕事にしない")
    m.add_argument("--include-tables", action="store_true"); m.add_argument("--min-chars", type=int, default=0)
    m.add_argument("--limit", type=int, default=0); m.add_argument("--sample", type=int, default=0)
    m.add_argument("--per-job", type=int, default=10)
    m.add_argument("--host-root", default="", help="コンテナの中で作るとき、リポジトリのホストでの絶対パス")
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True); c.add_argument("--src", required=True)
    c.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    {"make": cmd_make, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
