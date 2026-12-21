# -*- coding: utf-8 -*-
"""SoG の生成 (論文 3.3) を Claude Code のエージェントに書かせるための、仕事の切り分けと回収 (2026-12-18)。

sog_graph.py select が選んだ経路 (selected_h<hop>.jsonl) を読み、経路 1 本につき 1 本の文章を書かせる。
  type=cot … 段階的な推論 (論文の Chain-of-Thought。図 5)。経路のチャンクを因果の連鎖として叙述し、問いと推論つきの答えを書く
  type=cc  … 対比による明確化 (論文の Contrastive Clarifying。図 6)。使用回数の少ないエンティティの組を比べる
回収では SPA と同じ検査 (前置きの除去・数値と条番号の照合) に加え、すべての断片の文書に触れているか、
CoT の問いと答えがあるか、本文に「断片」の語が無いかを確かめる。

  # 仕事を作る: 選んだ経路から、型・ホップごとの本数を指定して (または束の範囲で) 取り、1 つの仕事に K 本ずつまとめる
  python3 scripts/augment/sog_agent_jobs.py make --run data/dummy_main_v3/aug/sog/pilot \\
      --src data/dummy_main_v3/corpus_md_fig.jsonl --graph data/dummy_main_v3/aug/sog/graph \\
      --selected selected_h1.jsonl,selected_h2.jsonl,selected_ref_h1.jsonl,selected_ref_h2.jsonl --subsets 0-0 \\
      --take cot_h1=20,cot_h2=12,cc=12,ref_h1=12,ref_h2=8 --per-job 8
  python3 scripts/augment/sog_agent_jobs.py make --run .../sog/p0 --src ... --graph ... \\
      --selected selected_h1.jsonl,selected_h2.jsonl --subsets 0-1 --per-job 10
  # 回収する (何度やってもよい。済んだ鍵は飛ばす)
  python3 scripts/augment/sog_agent_jobs.py collect --run data/dummy_main_v3/aug/sog/pilot --src ...
出力: <run>/jobs/job_NNNN.md (エージェントに渡す)、<run>/out/job_NNNN/<経路>.txt (エージェントが書く)、
      <run>/sog_agent.jsonl (採用)、.rejected (不採用)、<run>/missing.json (書かれていない鍵)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guards  # noqa: E402
import run_spa as R  # noqa: E402
from prompts import SOG_CC_RULES, SOG_COMMON, SOG_COT_RULES, SOG_LINK_RULES  # noqa: E402

SEP = "====="
TYPE_JA = {"cot": "段階的な推論 (CoT)", "cc": "対比による明確化 (CC)"}
META_WORDS = ("断片", "フラグメント", "与えられた文章")


def foreign_kanji(text: str, src: str) -> list[str]:
    """漢字のうち日本語の字集合 (cp932) に無く、原文にも無いもの。常駐の LLM が簡体字 (规・设 など) を混ぜるのを拾う。"""
    bad = []
    for c in dict.fromkeys(text):
        if "\u4e00" <= c <= "\u9fff" and c not in src:
            try:
                c.encode("cp932")
            except UnicodeEncodeError:
                bad.append(c)
    return bad


def read_jsonl(p: Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- 入力の組み立て (エージェントと run_sog.py で共通)
def doc_label(c: dict) -> str:
    """文書番号と文書名 (見出しの 2 段目)。例: SDB-A501 補機設計の総則"""
    parts = (c.get("section") or "").split(" > ")
    name = parts[1] if len(parts) >= 2 else ""
    num = guards.title_for(c)
    return f"{num} {name}".strip()


def fragments_block(C: list[dict], path: dict) -> str:
    """経路のチャンクを「断片」として並べる。CoT はエンティティのつながりも示す。"""
    lines = []
    labels = path.get("labels") or path.get("entities") or []
    if path["type"] == "cot" and path.get("link") == "ref":
        lines += ["## 経路 (断片をつなぐ参照)",
                  " → ".join(f"{lb} (断片 {k + 1})" for k, lb in enumerate(labels)),
                  "断片 k の本文が、断片 k+1 の文書 (と項) を参照している。参照の先の断片は、参照された文書の中で起点に近い部分であり、参照された項そのものとは限らない。", ""]
    elif path["type"] == "cot":
        lines += ["## 経路 (断片をつなぐエンティティ)",
                  " → ".join(f"{lb} (断片 {k + 1})" for k, lb in enumerate(labels)),
                  "断片 k と断片 k+1 は、上のエンティティの共起でつながっている。つながりの強さは断片ごとに違う。", ""]
    else:
        lines += ["## 着目するエンティティ", "、".join(f"{lb} (断片 {k + 1})" for k, lb in enumerate(labels)), ""]
    for k, i in enumerate(path["chunks"]):
        c = C[i]
        lines += [f"## 断片 {k + 1} (文書: {doc_label(c)} / 見出し: {c.get('section', '')})"]
        ctx = guards.context_block(C, i).strip()
        if ctx:
            lines += ["(この断片は節の途中から始まる。次は直前の内容で、意味を取るためだけに使う)",
                      "\n".join(l for l in ctx.splitlines() if l.startswith("- "))]
        lines += [c["text"].strip(), ""]
    return "\n".join(lines)


def rules_for(typ: str) -> str:
    return SOG_COT_RULES if typ == "cot" else SOG_CC_RULES


def build_prompt(C: list[dict], path: dict) -> str:
    """1 本分の完全な指示文 (run_sog.py が OpenAI 互換の窓口に送る形)。"""
    return "\n\n".join([rules_for(path["type"]), SOG_LINK_RULES, SOG_COMMON.strip(),
                        "# 入力", fragments_block(C, path)])


def source_text(C: list[dict], path: dict) -> str:
    """数値の照合に使う原文 (断片の本文と、渡した直前の文脈)。"""
    out = []
    for i in path["chunks"]:
        out.append(C[i]["text"])
        out.append(guards.context_block(C, i))
    return "\n".join(out)


def check_output(C: list[dict], path: dict, raw: str) -> tuple[str | None, str | None, list]:
    """(採用テキスト, 不採用の理由, 原文に無い数)。"""
    text, note = R.clean_output(guards.fix_kana_numerals(raw))
    if text is None:
        return None, note, []
    docs = [guards.title_for(C[i]) for i in path["chunks"]]
    ok, why, extra = guards.verify(text, source_text(C, path), " ".join(docs))
    if not ok:
        return None, why, extra
    miss = [d for d in dict.fromkeys(docs) if d and d not in text]
    if miss:
        return None, "断片の文書に触れていない", miss
    if path["type"] == "cot" and not (re.search(r"^問[:：]", text, re.M) and re.search(r"^答え?[:：]", text, re.M)):
        return None, "問いと答えが無い", []
    meta = [w for w in META_WORDS if w in text]
    if meta:
        return None, "メタの語", meta
    odd = foreign_kanji(text, source_text(C, path))
    if odd:
        return None, "日本語に無い字", odd
    return text, note, extra


# ---------------------------------------------------------------- 仕事の作成
def job_header(name: str, types: set[str]) -> str:
    lines = [f"# SoG の生成の仕事 {name}", "",
             "## あなたの役割", R.SYS, "",
             "## やること",
             "この後に並ぶ「経路」のそれぞれについて、指定された型の文章を 1 本書く。経路は、架空の社内規定の別々の文書から取った 2〜3 個の断片 (チャンク) と、それらをつなぐエンティティである。",
             "出力は継続事前学習の学習データに使う。文書をまたいで知識を結び付けて学ばせることが目的であり、断片に無い事実・数値・定め・つながりを 1 つでも混ぜるとモデルが誤った知識を覚える。",
             "1 本ごとに、その経路の指示だけを受けたつもりで独立に書くこと。後の経路ほど手を抜くことの無いよう、最後まで同じ質で書くこと。",
             "", "## 書き出しの形",
             "経路を 1 つ書き終えるごとに、各経路の見出しにある「書き出し先」のファイルに Write ツールで書く (1 経路 1 ファイル)。中身は次の形にする。",
             "```", f"{SEP} <鍵>", "<本文>", "```",
             f"鍵は見出しのとおり (例: 「{SEP} h1-000123|cot」)。本文には見出しの行・前置き・断り書き・型の名前を書かない。本文の中に「{SEP}」を書かない。",
             "全部書き終えたら、書き出し先のファイルが全経路分あることを確かめ、書いたファイルの数だけを 1 行で返すこと。ほかのファイルは読まない・変えない。", ""]
    for t in ("cot", "cc"):
        if t in types:
            lines += [f"## 型 {t}: {TYPE_JA[t]} の決まり (論文の指示文)", rules_for(t), ""]
    lines += [SOG_LINK_RULES, "", SOG_COMMON.strip(), ""]
    return "\n".join(lines)


def path_block(C: list[dict], path: dict, key: str, out_file: str) -> str:
    return "\n".join(["", "---", "", f"# 経路 {path['pid']} (型 {path['type']}: {TYPE_JA[path['type']]}、{len(path['chunks'])} 断片)",
                      f"- 書き出し先: {out_file}", f"- 鍵: {key}", "", fragments_block(C, path)])


def group_of(p: dict) -> str:
    """試作の取り分けの単位: cc / cot_h1・cot_h2 (共起の経路) / ref_h1・ref_h2 (参照の経路)。"""
    if p["type"] == "cc":
        return "cc"
    return f"{'ref' if p.get('link') == 'ref' else 'cot'}_h{p.get('hop', 1)}"


def parse_take(spec: str) -> dict[str, int]:
    out = {}
    for part in filter(None, (x.strip() for x in spec.split(","))):
        k, _, v = part.partition("=")
        out[k.strip()] = int(v)
    return out


def load_selected(graph: Path, names: str, subsets: str) -> list[dict]:
    lo, hi = (0, 10 ** 9)
    if subsets:
        a, _, b = subsets.partition("-")
        lo, hi = int(a), int(b or a)
    out = []
    for n in filter(None, names.split(",")):
        out += [p for p in read_jsonl(graph / n) if lo <= p.get("subset", 0) <= hi]
    return out


def cmd_make(a):
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    run = Path(a.run)
    (run / "jobs").mkdir(parents=True, exist_ok=True)
    paths = load_selected(Path(a.graph), a.selected, a.subsets)
    if a.take:                                   # 型・ホップごとの本数を無作為に取る (試作用)
        rnd = random.Random(a.seed)
        want = parse_take(a.take)
        pool: dict[str, list] = {}
        for p in paths:
            pool.setdefault(group_of(p), []).append(p)
        picked = []
        for g, n in want.items():
            ps = pool.get(g, [])
            picked += rnd.sample(ps, min(n, len(ps)))
            if len(ps) < n:
                print(f"  {g}: 候補 {len(ps)} 本しかない (指定 {n})")
        paths = picked
    done = {r["key"] for r in read_jsonl(run / "sog_agent.jsonl")}
    todo = [p for p in paths if f"{p['pid']}|{p['type']}" not in done]
    start = len(list((run / "jobs").glob("job_*.md")))
    n_job = 0
    for j in range(0, len(todo), a.per_job):
        name = f"job_{start + n_job + 1:04d}"
        part = todo[j:j + a.per_job]
        body = [job_header(name, {p["type"] for p in part})]
        for p in part:
            key = f"{p['pid']}|{p['type']}"
            out_file = str((run / "out" / name / f"{p['pid']}.txt").resolve())
            body.append(path_block(C, p, key, out_file))
        (run / "jobs" / f"{name}.md").write_text("\n".join(body) + "\n", encoding="utf-8")
        (run / "out" / name).mkdir(parents=True, exist_ok=True)
        n_job += 1
    # 回収で使う経路の情報を残す
    with open(run / "paths.jsonl", "a", encoding="utf-8") as fh:
        for p in todo:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    kinds = {}
    for p in todo:
        kinds[group_of(p)] = kinds.get(group_of(p), 0) + 1
    print(f"仕事 {n_job} 個 (1 つに {a.per_job} 本、計 {len(todo)} 本 {kinds}) → {run / 'jobs'}")


# ---------------------------------------------------------------- 回収
def parse_out(p: Path) -> dict[str, str]:
    txt = p.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(rf"^{SEP}\s*([\w\-]+\|(?:cot|cc))\s*\n(.*?)(?=^{SEP}\s*[\w\-]+\|(?:cot|cc)\s*$|\Z)", txt, re.S | re.M):
        out[m.group(1)] = m.group(2).strip()
    return out


def cmd_collect(a):
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    run = Path(a.run)
    P = {f"{p['pid']}|{p['type']}": p for p in read_jsonl(run / "paths.jsonl")}
    acc_p, rej_p = run / "sog_agent.jsonl", run / "sog_agent.jsonl.rejected"
    done = {r["key"] for r in read_jsonl(acc_p)}
    seen_rej = {(r["key"], r.get("file")) for r in read_jsonl(rej_p)}
    want = {}
    for jf in sorted((run / "jobs").glob("job_*.md")):
        for m in re.finditer(r"^- 鍵: (.+)$", jf.read_text(encoding="utf-8"), re.M):
            want[m.group(1).strip()] = jf.stem
    cnt = {"採用": 0, "不採用": 0, "字数": 0}
    reasons: dict[str, int] = {}
    with open(acc_p, "a", encoding="utf-8") as fa, open(rej_p, "a", encoding="utf-8") as fr:
        for f in sorted((run / "out").glob("job_*/*.txt")):
            for k, raw in parse_out(f).items():
                if k in done or k not in want or k not in P or (k, str(f)) in seen_rej:
                    continue
                p = P[k]
                text, note, extra = check_output(C, p, raw)
                if text is None:
                    fr.write(json.dumps({"key": k, "reason": note, "extra": extra, "text": raw, "file": str(f)}, ensure_ascii=False) + "\n")
                    cnt["不採用"] += 1; reasons[note] = reasons.get(note, 0) + 1
                    continue
                docs = [C[i].get("doc", "") for i in p["chunks"]]
                rec = {"text": text, "kind": f"sog_{p['type']}", "key": k, "pid": p["pid"], "type": p["type"],
                       "hop": p.get("hop", 1), "subset": p.get("subset"), "src_idxs": p["chunks"], "docs": docs,
                       "doc": docs[0], "src_key": f"sog:{p['pid']}", "entities": p.get("labels") or p.get("entities"),
                       "title": " / ".join(dict.fromkeys(doc_label(C[i]) for i in p["chunks"])),
                       "corpus": Path(a.src).name, "model": a.model, "made_by": "claude-code-agent", "job": want[k]}
                fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done.add(k); cnt["採用"] += 1; cnt["字数"] += len(text)
    missing = sorted(k for k in want if k not in done)
    json.dump(missing, open(run / "missing.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(json.dumps({"今回": cnt, "不採用の理由": reasons, "採用の累計": len(read_jsonl(acc_p)), "鍵の数": len(want),
                      "まだ無い鍵": len(missing)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--run", required=True); m.add_argument("--src", required=True)
    m.add_argument("--graph", required=True, help="sog_graph.py の作業の置き場")
    m.add_argument("--selected", default="selected_h1.jsonl", help="選んだ経路のファイル名 (カンマ区切り)")
    m.add_argument("--subsets", default="", help="使う束の範囲 (例 0-1)")
    m.add_argument("--take", default="", help="型・ホップごとの本数を無作為に取る (例 cot_h1=24,cot_h2=16,cc=16)")
    m.add_argument("--per-job", type=int, default=10); m.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True); c.add_argument("--src", required=True)
    c.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    {"make": cmd_make, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
