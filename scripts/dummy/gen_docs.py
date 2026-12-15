#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""事実の台帳から、ダミーの社内規定の本文を作る (2026-11-21)。

流れ (不合格が無くなるか、上限の回数まで繰り返す):
  1. 台帳を点検する (ledger.py)。不合格があれば、本文は作らない
  2. 本文が無い文書と、点検で不合格の文書を、生成モデルに書かせる
     (2 回目からは、前回の本文と不合格の理由を渡し、その点だけを直させる)
  3. 書いた文書と、その文書を参照している文書を、点検し直す (doc_check.py)
  4. 不合格が残っていれば 2. に戻る
  5. 最後に、全部の文書をもう一度点検する

  python3 scripts/dummy/gen_docs.py [--root data/dummy_main] [--docs SDB-G001 ...] [--max-rounds 4] [--workers 4] [--fresh]
  python3 scripts/dummy/gen_docs.py --dry-run --docs SDB-P102      # 指示文だけを表示する

生成モデル (--provider):
  vllm      … OpenAI 互換の接続先 (環境変数 VLLM_ENDPOINT・VLLM_MODEL。既定は常駐の Gemma 4)
  anthropic … Claude API (公式 SDK。鍵は環境変数 ANTHROPIC_API_KEY、モデルは --model。既定 claude-haiku-5-5)
--tag を付けると、本文は docs_<tag>/、結果は report_<tag>.json に分けて書く (書き手の比較用)。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_check import check_doc, ext_name  # noqa: E402
from ledger import ROOT, Ledger  # noqa: E402

ENDPOINT = os.environ.get("VLLM_ENDPOINT", "http://localhost:8000/v1").rstrip("/")
MODEL = os.environ.get("VLLM_MODEL", "google/gemma-4-26B-A4B-it")
SYSTEM = ("あなたは、ボイラの製造会社の設計部門で、社内の設計規定を起草する技術者である。"
          "与えられた「事実の台帳」だけをもとに、規定の本文を Markdown で書く。台帳に無い事実、数値、文書番号は書かない。")
OTHER_SIDE = "先の文書の側の問題"


def render_ledger(L: Ledger, doc: str) -> str:
    d = L.docs[doc]
    tables = {t["section"]: t for t in d["tables"]}
    secs = {s["no"]: s for s in d["sections"]}
    out = []
    for no, title in L.outline(doc):
        out.append(f"### 項 {no} {title}")
        s = secs.get(no)
        if s and s.get("notes"):
            out.append(f"書く内容: {s['notes']}")
        for f in (s or {}).get("facts", []):
            must = f"  〔同じ文に入れる語〕{'、'.join(f['must'])}" if f.get("must") else ""
            t = f["type"]
            if t == "value":
                law = f"  〔この値だけが社内値である。値を書く文と同じ文に、「{f['law']}」の定めより厳しく定めていることを書く。法令の側の値は書かない〕" if f.get("law") else ""
                out.append(f"- 〔値〕{f['subject']}: {f['value']}{must}{law}")
            elif t == "ref":
                tdoc, tsec = f["to"].split("#")
                out.append(f"- 〔参照〕{f['subject']} → 「{tdoc} の {tsec} による」と書く。値は書かない")
            elif t == "override":
                b = L.facts[f["of"]]
                out.append(f"- 〔上書き〕{f['subject']}: {f['value']}。「{b['doc']} の {b['sec']} の値に代えて」適用する、と書く。代えられる側の値は書かない{must}")
            elif t == "restate":
                out.append(f"- 〔値〕{f['subject']}: {L.resolve(f['id'])['value']}{must}")
            elif t == "defer":
                out.append(f"- 〔委ねる〕{f['subject']} → 「{ext_name(L, doc, f['external'])} による」と書く。値は書かない")
        for i, fg in enumerate(d.get("figures", []), 1):
            if str(fg["section"]) == no:
                out.append(f"- 〔図〕図 {i}「{fg['caption']}」がこの項に付く。本文では「図 {i} による」「図 {i} に示す」のように図を指す文を書く。"
                           "図の中の寸法や値は本文に書かない。図そのものや図の題の行は書かない (あとで機械的に貼る)")
        tb = tables.get(no)
        if tb:
            out.append(f"- 〔表〕{tb['caption']}。次の表を、行も値も変えずに載せる")
            out.append("| " + " | ".join(tb["columns"]) + " |")
            out.append("|" + "---|" * len(tb["columns"]))
            out += ["| " + " | ".join(r) + " |" for r in tb["rows"]]
            if tb.get("note"):
                out.append(f"  表の注として書くこと: {tb['note']}")
            for r in tb.get("refs", []):
                out.append(f"  表の注では「{r.replace('#', ' の ')}」の形で指す")
        out.append("")
    return "\n".join(out)


def glossary_rule(L: Ledger, doc: str) -> str:
    """社内の用語の決まり。用語集の文書には付けない (そこでは両方の語を書く)"""
    w = L.world
    if doc == w.get("glossary_doc") or not w.get("glossary"):
        return ""
    pairs = [(g["term"], g["std"]) for g in w["glossary"]] + [(e["alias"], e["name"]) for e in w["external_docs"] if e.get("alias")]
    return ("12. この会社は、次の社内の用語を使う。台帳の語をそのまま使い、右側の一般の用語は本文に一度も書かない。"
            "社内の用語に、一般の用語での言い換えや括弧の説明を付けない。意味を説明するときも、一般の用語の名前は出さない\n   "
            + "、".join(f"{t} (一般には {s})" for t, s in pairs) + "\n")


def build_prompt(L: Ledger, doc: str, prev: str | None = None, errors: list[str] | None = None) -> str:
    d = L.docs[doc]; w = L.world
    dept = next((x["name"] for x in w["departments"] if x["abbr"] == d["owner"]), d["owner"])
    lo, hi = w["doc_chars"]
    head = f"""次の「事実の台帳」から、設計規定「{doc} {d['title']}」の本文を書いてください。

## 書式
- 本文は、最初の項の見出し (「## 1. 題」) から書き始める。表題、表紙の表、改正来歴は書かない (あとで機械的に付ける)
- 項の見出しは、台帳の「項」と同じ番号と題にする。1、2、3 のような項は「## 1. 題」、3.1 のような項は「### 3.1 題」と書く。台帳に無い項を足さない。項の順を変えない

## 決まり
1. 〔値〕は、決められた項に、一字も変えずに書く。その値を書く文には、〔同じ文に入れる語〕を全部入れる
2. 〔参照〕は「SDB-P101 の 3.1 による」のように、文書番号と項の番号で指す。参照の先に書いてある値は、知っていても書かない
3. 〔委ねる〕は、委ねる先の文書の名前を挙げる。値は書かない
4. 台帳に無い「単位の付いた数値」(mm、℃、%、MPa、年、分、回、倍、本 など) を書かない。例として挙げる数値も書かない
5. 台帳に無い文書番号、様式の番号、会議の名前、部門の名前を作らない
6. 字数は {lo + 500:,}〜{hi - 1500:,} 字とする。足してよい文章は、台帳の定めの理由の説明と、用語の説明だけである
7. 台帳に無い定めを作らない。「〜しなければならない」「〜する必要がある」「〜するものとする」「〜が望ましい」のような決まりの文は、台帳の事実を書く文だけにする
8. 誰が行うか (部門、担当者、承認者) と、手順・時期・扱いは、台帳にあるものだけを書く。台帳のその項に無い部門の名前を書かない
9. {'。'.join(w['style'])}
10. 部門は略称 ({'、'.join(x['abbr'] for x in w['departments'])}) で書く。会社は「{w['company']['in_text']}」と書く
11. 本文だけを出力する。前置きや説明、コードの囲みを付けない
{glossary_rule(L, doc)}
## 事実の台帳
{render_ledger(L, doc)}
"""
    if prev and errors:
        head += ("\n## 前回の本文の不合格の点\n前回の本文は、次の点で点検に通らなかった。この点だけを直し、ほかの部分は変えずに、最初の項の見出しから最後の項までを、もう一度出力してください。字数が足りないときは、各項に、その定めの理由と背景の説明を足す。\n"
                 + "\n".join(f"- {e}" for e in errors) + "\n\n## 前回の本文\n" + prev + "\n")
    return head


def assemble(L: Ledger, doc: str, body: str) -> str:
    """生成モデルが書いた項の本文に、表題・表紙の表・改正来歴を機械的に付ける"""
    d = L.docs[doc]; w = L.world
    dept = next((x["name"] for x in w["departments"] if x["abbr"] == d["owner"]), d["owner"])
    lines = body.replace("\r", "").split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.startswith("## ")), 0)
    end = next((i for i, ln in enumerate(lines) if i > start and re.match(r"^#{1,4}\s*(?:\d+[.．]?\s*)?改正来歴", ln)), len(lines))
    head = [f"# {d['title']}", "", "| 項目 | 内容 |", "|---|---|", f"| 文書番号 | {doc} |", f"| 改正記号 | {d['rev']}（{d['rev_date']}） |",
            f"| 主管部門 | {w['company']['division']} {dept}（{d['owner']}） |", ""]
    hist = ["", "## 改正来歴", ""]
    for r in d["revisions"]:
        hist.append(f"- {r['rev']}: {r['date']} {r['note']}" + (f"（{r['from']} → {r['to']}）" if "from" in r else ""))
    return "\n".join(head + lines[start:end]).rstrip() + "\n" + "\n".join(hist) + "\n"


PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}   # 100 万トークンあたりのドル (入力, 出力)
_client = None


def strip_fence(text: str) -> str:
    text = re.sub(r"^```(?:markdown|md)?\s*\n", "", text.strip()); text = re.sub(r"\n```\s*$", "", text)
    return text.strip() + "\n"


def call_claude(prompt: str, model: str, max_tokens: int) -> tuple[str, dict]:
    """Claude API で本文を書かせる。思考は既定 (adaptive) のまま、温度などは指定しない (指定すると拒否される)"""
    import anthropic
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=4)
    try:
        r = _client.messages.create(model=model, max_tokens=max_tokens, system=SYSTEM, messages=[{"role": "user", "content": prompt}])
    except anthropic.RateLimitError as e:
        return "", dict(out_tokens=0, in_tokens=0, finish=f"error: 利用の上限 ({e.status_code})")
    except anthropic.APIStatusError as e:
        return "", dict(out_tokens=0, in_tokens=0, finish=f"error: {e.status_code} {str(e.message)[:200]}")
    except anthropic.APIConnectionError as e:
        return "", dict(out_tokens=0, in_tokens=0, finish=f"error: 接続できない ({type(e).__name__})")
    text = "".join(b.text for b in r.content if b.type == "text")
    finish = {"end_turn": "stop", "max_tokens": "length"}.get(r.stop_reason, r.stop_reason)
    return strip_fence(text), dict(out_tokens=r.usage.output_tokens, in_tokens=r.usage.input_tokens, finish=finish)


def call_llm(prompt: str, temperature: float, max_tokens: int) -> tuple[str, dict]:
    body = json.dumps(dict(model=MODEL, temperature=temperature, max_tokens=max_tokens,
                           messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])).encode()
    req = urllib.request.Request(ENDPOINT + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "EMPTY")})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    text = (r["choices"][0]["message"]["content"] or "").strip()
    return strip_fence(text), dict(out_tokens=(r.get("usage") or {}).get("completion_tokens", 0), in_tokens=(r.get("usage") or {}).get("prompt_tokens", 0),
                                   finish=r["choices"][0].get("finish_reason"))


def main():
    ap = argparse.ArgumentParser(description="事実の台帳から本文を作り、点検と書き直しを繰り返す")
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
    ap.add_argument("--docs", nargs="*")
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 なら vllm 7000・anthropic 16000")
    ap.add_argument("--provider", choices=["vllm", "anthropic"], default="vllm")
    ap.add_argument("--model", help="anthropic のときのモデル (既定 claude-haiku-5-5)。vllm は環境変数 VLLM_MODEL")
    ap.add_argument("--tag", help="本文を docs_<tag>/、結果を report_<tag>.json に書く")
    ap.add_argument("--fresh", action="store_true", help="今ある本文を使わず、作り直す")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.root); L = Ledger(root)
    E, W, info = L.check()
    if E:
        print(f"台帳の点検が不合格 ({len(E)} 件)。本文は作らない。python3 scripts/dummy/ledger.py check で確かめる"); sys.exit(1)
    targets = a.docs or sorted(L.docs)
    if a.dry_run:
        print(build_prompt(L, targets[0])); return
    model = (a.model or "claude-haiku-5-5") if a.provider == "anthropic" else MODEL
    max_tokens = a.max_tokens or (16000 if a.provider == "anthropic" else 7000)
    out = root / (f"docs_{a.tag}" if a.tag else "docs"); rounds_dir = out / "_rounds"; rounds_dir.mkdir(parents=True, exist_ok=True)
    texts = {} if a.fresh else {p.stem: p.read_text(encoding="utf-8") for p in out.glob("*.md")}
    state = {d: dict(rounds=0, history=[]) for d in targets}
    errors = {d: (check_doc(L, d, texts[d], texts) if d in texts else ["本文がまだ無い"]) for d in targets}
    t0 = time.time(); tok = 0; tok_in = 0
    for rnd in range(1, a.max_rounds + 1):
        # 自分の側で直せる不合格がある文書だけを書かせる (参照の先の側の問題は、先の文書が直るのを待つ)
        todo = [d for d in targets if [e for e in errors[d] if OTHER_SIDE not in e]]
        if not todo:
            break
        print(f"== {rnd} 回目: 書く文書 {len(todo)} 本 {todo}", flush=True)

        def work(d):
            mine = [e for e in errors[d] if OTHER_SIDE not in e and e != "本文がまだ無い"]
            prompt = build_prompt(L, d, texts.get(d) if mine else None, mine or None)
            if a.provider == "anthropic":
                return d, call_claude(prompt, model, max_tokens)
            return d, call_llm(prompt, 0.5 if not mine else 0.3, max_tokens)

        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for d, (text, meta) in ex.map(work, todo):
                tok += meta["out_tokens"]; tok_in += meta.get("in_tokens", 0)
                if str(meta["finish"]).startswith("error") or not text.strip():
                    print(f"   ! {d}: 書けなかった ({meta['finish']})", flush=True); continue
                if meta["finish"] not in ("stop", "length"):
                    print(f"   ! {d}: 終わり方が通常でない ({meta['finish']})", flush=True)
                text = assemble(L, d, text)
                texts[d] = text
                (out / f"{d}.md").write_text(text, encoding="utf-8")
                (rounds_dir / f"{d}.r{rnd}.md").write_text(text, encoding="utf-8")
                state[d]["rounds"] = rnd
                if meta["finish"] == "length":
                    print(f"   ! {d}: 出力が上限で切れた", flush=True)
        # 書いた文書と、それを参照している文書を点検し直す
        recheck = set(todo)
        for d in todo:
            recheck |= {x for x in L.dependents(d) if x in targets}
        for d in sorted(recheck):
            errors[d] = check_doc(L, d, texts[d], texts) if d in texts else ["本文がまだ無い"]
            state[d]["history"].append(dict(round=rnd, chars=len(texts.get(d, "")), errors=errors[d], rewritten=d in todo))
        ng = [d for d in targets if errors[d]]
        print(f"   点検し直した文書 {len(recheck)} 本 (書いた {len(todo)} 本 + 参照している側 {len(recheck) - len(todo)} 本) → 不合格 {len(ng)} 本", flush=True)
        for d in ng:
            print(f"   [NG] {d}: " + " / ".join(e[:70] for e in errors[d][:4]) + (f" …ほか {len(errors[d]) - 4} 件" if len(errors[d]) > 4 else ""), flush=True)
    # 最後に、全部の文書をもう一度点検する
    final = {d: (check_doc(L, d, texts[d], texts) if d in texts else ["本文がまだ無い"]) for d in targets}
    ok = [d for d in targets if not final[d]]
    price = PRICE.get(model)
    cost = round(tok_in / 1e6 * price[0] + tok / 1e6 * price[1], 4) if a.provider == "anthropic" and price else None
    report = dict(model=model, provider=a.provider, in_tokens=tok_in, cost_usd=cost, docs=len(targets), passed=len(ok), failed={d: final[d] for d in targets if final[d]},
                  rounds={d: state[d]["rounds"] for d in targets}, chars={d: len(texts.get(d, "")) for d in targets},
                  out_tokens=tok, seconds=round(time.time() - t0), state=state, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(report, open(root / (f"report_{a.tag}.json" if a.tag else "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"== 終わり: 合格 {len(ok)} / {len(targets)} 本、書いた回数 {dict(sorted(report['rounds'].items()))}、入力 {tok_in:,}・出力 {tok:,} トークン、{report['seconds']} 秒" + (f"、約 {cost} ドル" if cost is not None else ""))
    for d in targets:
        if final[d]:
            print(f"   [NG] {d}:" + "".join(f"\n        - {e}" for e in final[d]))
    sys.exit(0 if len(ok) == len(targets) else 1)


if __name__ == "__main__":
    main()
