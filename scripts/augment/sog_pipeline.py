#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の一括実行: 参照関係の抽出 → チャンクペアの選定 → 生成と品質チェック → 学習データの出力

学習コンソールの「学習データの作成 > SoG」が、処理用コンテナでこのファイルを起動する。コマンドラインからも実行できる。
Graph Builder とデータベースは使用しない。生成は OpenAI 互換の LLM エンドポイント (稼働中の vLLM など) に要求する。GPU コンテナは起動しない。

  links     参照関係を抽出し、生成対象のチャンクペアを選定する (ルールだけで処理し、LLM は使用しない)
  trial     サンプル生成。未生成のチャンクペアから無作為に --n 件を抽出して生成する
  generate  全件生成。残りのチャンクペアをすべて生成する。品質チェックで不採用となった場合の再生成は 1 回までとする
  export    採用した生成文を <data-dir>/CPT/<name>.jsonl に出力する。生成条件を <name>.sog.json に記録する
  all       links → generate → export を続けて実行する

  RUN=../llm-trainer/outputs/sog/demo
  python3 scripts/augment/sog_pipeline.py all --run $RUN --src data/dummy_main_v3/corpus_md_fig.jsonl \\
      --holdout data/dummy_main_v3/holdout_docs.txt --endpoint http://localhost:8000/v1 --model qwen4-35b-a3b \\
      --name sog-demo --data-dir ../llm-trainer/data

実行フォルダ (--run) の中身:
  state.json   処理の段階と本数 (画面が読む)      worker.log  記録
  links.json   参照リンクの結果と入力のハッシュ    graph/      組 (sog_graph.py・sog_agent_jobs.py と同じ形)
  gen/<モデルと設定>/  settings.json、texts.jsonl (採用)、texts.jsonl.rejected (不採用)、trial.json、summary.json
止めても、同じ指定で起動し直せば続きから作る。モデル・設定・指示文のどれかが変わると別のフォルダになり、混ざらない。
同じ生成条件でエンドポイントを切り替える場合は、新しい実行フォルダを指定する。
同じ置き場で同時に動かせるのは 1 つだけである (置き場の .lock で確かめる)。
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import queue
import random
import re
import signal
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sog_links as L  # noqa: E402
from sog_options import parse_extra_body, validate_extra_body  # noqa: E402

SELECTED = f"selected{L.TAG}_h1.jsonl"
AVG_TOKENS = 884          # 参照 1 ホップの文章 1 本の平均 (12/18 の試作 12 本、Gemma 4 12B のトークナイザ)。書いた後は実測に替える
TRIAL_N = 20
MAX_REJECTS = 2           # 1 つの組を書くのは 2 回まで
MAX_ERRORS = 8            # 1 本も書けないまま、この数の組で要求に失敗したら止める (学習の開始などで LLM が止まったとき)
ERROR_WAIT_S = 1.0
TEMPERATURE, MAX_TOKENS, TIMEOUT_S = 0.7, 8000, 600
TOKENIZER = "shared/models/hub/models--google--gemma-4-12B-it/snapshots/*/tokenizer.json"
TEXT_SCRIPTS = ("scripts/prompts.py", "scripts/augment/sog_agent_jobs.py", "scripts/augment/guards.py", "scripts/augment/run_spa.py")   # 指示文と検査
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,79}")
STOP = threading.Event()
BREAKABLE = threading.Event()   # 参照リンクの計算中。止めてもやり直すだけなので、区切りを待たずに計算を打ち切る
LAUNCHING = "処理用コンテナの起動"   # 学習コンソールが起動の前に書く段階の名前
LOCK_WAIT_S = 5.0


class JobError(Exception):
    """利用者に見せる失敗の理由。"""


class Stopped(Exception):
    pass


# ---------------------------------------------------------------- ファイル
def write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    try:
        v = json.loads(Path(path).read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def read_lines(path: Path, *, resume: bool = False) -> list[dict]:
    """追記で書く JSONL を読む。改行の無い最後の行は、JSON として読めれば 1 件とし、読めなければ書きかけとして読まない
    (学習コンソールの read_rows と同じ扱い)。ファイルを変えるのは追記を再開するとき (resume) だけで、書きかけの行を
    取り除き、改行だけを欠く完全な行には改行を足す。途中の行が読めないときは止める (強制終了では起きない形の破損)。"""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        start = data.rfind(b"\n") + 1
        try:
            json.loads(data[start:])
        except ValueError:                      # 書きかけ
            if resume:
                os.truncate(path, start)
            data = data[:start]
        else:                                   # 改行だけを欠く完全な行
            if resume:
                with path.open("ab") as fh:
                    fh.write(b"\n")
    rows = []
    for n, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise JobError(f"{path.name} の {n} 行目を JSON として読み込めない。この行を削除してから再度実行する。"
                           "削除した行のチャンクペアは、次の生成の対象になる。") from None
    return rows


def has_history(gen: Path) -> bool:
    """採否の記録が 1 行でも書かれているか (書きかけの行を含む)。"""
    return any((gen / n).is_file() and (gen / n).stat().st_size for n in ("texts.jsonl", "texts.jsonl.rejected"))


class Job:
    """状態ファイルと記録。"""

    def __init__(self, run: Path, action: str):
        self.run, self.last = Path(run), 0.0
        self.run.mkdir(parents=True, exist_ok=True)
        self.state = {"phase": "running", "action": action, "started": time.time(), "step": "準備"}
        self.save()

    def save(self):
        self.state["updated"] = self.last = time.time()
        write_json(self.run / "state.json", self.state)

    def update(self, **kw):
        step = kw.get("step", self.state["step"]) != self.state["step"]
        self.state.update(kw)
        if step:
            self.log(f"== {kw['step']}")
        if step or time.time() - self.last > 0.5:
            self.save()

    def log(self, text: str):
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.run / "worker.log", "a", encoding="utf-8") as fh:
            fh.write("".join(f"[{stamp}] {line}\n" for line in text.rstrip().splitlines()))
        print(text.rstrip(), flush=True)


# ---------------------------------------------------------------- トークン数
class Tokens:
    """トークン数。Gemma 4 12B のトークナイザがあれば実測、無ければ 1 字 0.57 トークンで見積もる。"""

    def __init__(self):
        self.tok, self.mode = None, "推定値 (1 文字 = 0.57 トークン)"
        files = sorted(ROOT.parents[1].glob(TOKENIZER))
        if files:
            try:
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(str(files[0]))
                self.mode = "Gemma 4 12B のトークナイザによる実測値"
            except Exception:  # noqa: BLE001  トークナイザが読めなくても、見積りで続ける
                pass

    def count(self, texts: list[str]) -> int:
        if self.tok is None:
            return sum(int(len(t) * 0.57) for t in texts)
        return sum(len(e.ids) for k in range(0, len(texts), 1000)
                   for e in self.tok.encode_batch(texts[k:k + 1000], add_special_tokens=False))


# ---------------------------------------------------------------- 1. 参照リンクの作成と組の選択
def do_links(job: Job, a) -> None:
    import sog_graph as SG
    src, holdout = Path(a.src).resolve(), Path(a.holdout).resolve() if a.holdout else None
    inp = {"src": str(src), "sha256": L.sha256(src), "holdout": str(holdout) if holdout else None,
           "holdout_sha256": L.sha256(holdout) if holdout else None}
    old = read_json(job.run / "links.json")
    if old:
        if old.get("input") == inp:
            job.log("参照関係は抽出済みのため、再利用する。")
            return
        raise JobError("この実行フォルダでは、別のコーパスの参照関係を抽出済みである。新しい実行フォルダを指定する。")
    rules = {**L.rules_info(), "sog_links_sha256": L.sha256(L.__file__)}
    if not rules["unchanged"]:
        raise JobError("参照抽出ルールのファイルが、取り込み時の内容と異なる。sog_refs のファイルを元に戻す。")
    job.update(step="入力の確認")
    try:
        C = L.load_corpus(src)
    except ValueError as e:
        raise JobError(f"コーパスを読み込めない。{e}。") from None
    held = L.load_holdout(holdout)
    unknown = sorted(held - {c["doc"] for c in C})
    if holdout and len(unknown) == len(held):
        raise JobError(f"評価用の除外文書の一覧 {holdout.name} に、コーパスの文書と一致するものがない。1 行に 1 文書とし、コーパスの doc の値を記載する (例: {C[0]['doc']})。")
    if unknown:
        job.log(f"評価用の除外文書のうち {len(unknown)} 文書がコーパスに存在しない: {'、'.join(unknown[:5])}")
    if not {c["doc"] for c in C} - held:
        raise JobError("評価用の文書を除外すると、対象の文書がなくなる。")
    job.update(step="参照関係の抽出")
    if STOP.is_set():
        raise Stopped
    BREAKABLE.set()
    try:
        g = L.build(C, held)
    except ValueError as e:
        raise JobError(f"参照関係を抽出できない。{e}。") from None
    job.update(step="チャンクペアの選定")
    graph = job.run / "graph"
    n = L.write_graph(graph, C, g)
    if n:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            SG.cmd_select(argparse.Namespace(work=str(graph), hop=1, src=str(src), r=1.0, l=max(2, len(g["idx"]) // 2), max_subsets=0,
                                             seed=42, no_cc=True, tag=L.TAG))     # l は既定と同じ値。1 になると選択が終わらないので 2 以上にする
        picked = len(read_lines(graph / SELECTED))
        if picked != n:
            raise JobError(f"チャンクペアの選定件数が一致しない (抽出 {n}、選定 {picked})。")
    else:
        (graph / SELECTED).write_text("", encoding="utf-8")
    job.update(step="トークン数の計算")
    tokens = Tokens()
    write_json(job.run / "links.json", {
        "selected_sha256": L.sha256(graph / SELECTED),
        "input": inp, "rules": rules, "created": time.time(), "chunks": len(g["idx"]), "docs": g["docs"], "held_docs": len({c["doc"] for c in C} & held),
        "held_unknown": unknown, "to_held": g["to_held"],
        "source_tokens": tokens.count([C[i]["text"] for i in g["idx"]]), "token_mode": tokens.mode, "avg_tokens": AVG_TOKENS,
        "pairs": n, "covered": g["covered"], "marked": g["marked"], "document_only": g["document_only"], "external": g["external"],
        "unresolved": g["unresolved"],
        "examples": [{"from": L.label(C[p["a"]]), "to": L.label(C[p["b"]]), "quote": p["quote"]} for p in g["pairs"]]})
    job.log(f"チャンク {len(g['idx']):,}、チャンクペア {n:,}、対象チャンク {g['covered']:,}、未解決の参照 {len(g['unresolved']):,}")


# ---------------------------------------------------------------- 2. 生成と検査
def settings_of(a) -> dict:
    try:
        extra = parse_extra_body(a.extra_body)
    except ValueError as e:
        raise JobError(str(e)) from None
    return {"model": a.model, "extra_body": extra, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            "context_scope": "same_document",
            "scripts": {Path(n).name: L.sha256(ROOT / n) for n in TEXT_SCRIPTS}}


def slug(s: dict) -> str:
    """モデルと設定ごとのフォルダ名。設定か、指示文・検査のスクリプトが違えば別のフォルダになる。"""
    return re.sub(r"[^\w.\-]+", "_", s["model"]).strip("._")[:60] + "-" + hashlib.sha1(json.dumps(s, sort_keys=True).encode()).hexdigest()[:6]


def served_models(endpoint: str, timeout: float = 8) -> list[str]:
    with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=timeout) as r:
        return [m["id"] for m in json.load(r)["data"]]


def check_endpoint(endpoint: str, model: str) -> None:
    try:
        ids = served_models(endpoint)
    except Exception as e:  # noqa: BLE001
        raise JobError(f"LLM エンドポイント {endpoint} が応答しない ({type(e).__name__})。LLM の稼働状況を確認する。") from None
    if model not in ids:
        raise JobError(f"モデル {model} は、指定の LLM エンドポイントで提供されていない。使用できるモデル: {'、'.join(ids) or 'なし'}。")


def endpoint_state(endpoint: str) -> str:
    """要求が失敗したときに、LLM が止まっているのか、要求の側の問題かを分けて伝える。"""
    try:
        served_models(endpoint)
        return "LLM エンドポイントは応答しているため、リクエストの内容 (入力の長さや設定) を確認する。"
    except Exception:  # noqa: BLE001
        return "LLM エンドポイントが応答しない。LLM の稼働状況を確認する。"


def load_run(run: Path) -> tuple[dict, list[dict], list[dict]]:
    """(links.json, コーパス, 選んだ組)。組はコーパスの行の番号を指すので、入力が変わっていたら使わない。"""
    links = read_json(run / "links.json")
    if not links:
        raise JobError("参照関係が未抽出である。先に参照関係を抽出する。")
    inp = links["input"]
    src = Path(inp["src"])
    for path, digest in ((src, inp["sha256"]), (inp["holdout"] and Path(inp["holdout"]), inp["holdout_sha256"])):
        if path and (not path.is_file() or L.sha256(path) != digest):
            raise JobError(f"入力 {path.name} が、参照関係の抽出後に更新されている。新しい実行フォルダで、参照関係の抽出から再度実行する。")
    # 選定ファイルは追記ログと異なり、読み込み時に末尾を切り捨てない。
    try:
        raw = (run / "graph" / SELECTED).read_bytes()
        sel = [json.loads(line) for line in raw.splitlines() if line.strip()]
        keys = {key_of(p) for p in sel}
    except (OSError, ValueError, KeyError, TypeError):
        raise JobError("チャンクペアの選定ファイルを読み込めない。「新規作成」から参照関係の抽出を再度実行する。") from None
    if len(sel) != links["pairs"] or len(keys) != len(sel):
        raise JobError("選定したチャンクペアの件数が一致しないか、キーが重複している。「新規作成」から参照関係の抽出を再度実行する。")
    if not sel:
        raise JobError("生成の対象となるチャンクペアがない。コーパスに、別の文書への参照が見つからなかった。")
    # 修正前に抽出した組でも、除外文書を生成・出力に渡さない。
    C = L.load_corpus(src)
    held = L.load_holdout(inp["holdout"])
    for p in sel:
        indices = p.get("chunks")
        if (not isinstance(indices, list) or len(indices) != 2
                or any(type(i) is not int or i < 0 or i >= len(C) for i in indices)):
            raise JobError("選定したチャンクペアの行番号が不正である。「新規作成」から参照関係の抽出を再度実行する。")
        docs = [C[i]["doc"] for i in indices]
        if held.intersection(docs):
            raise JobError("チャンクペアに評価用の除外文書が含まれている。「新規作成」から参照関係の抽出を再度実行する。")
        if p.get("docs") != docs:
            raise JobError("選定したチャンクペアと原文の文書 ID が一致しない。「新規作成」から参照関係の抽出を再度実行する。")
    if "selected_sha256" in links and hashlib.sha256(raw).hexdigest() != links["selected_sha256"]:
        raise JobError("抽出後にチャンクペアの選定ファイルが変更された。「新規作成」から参照関係の抽出を再度実行する。")
    return links, C, sel


def key_of(p: dict) -> str:
    return f"{p['pid']}|{p['type']}"


def error_text(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        with contextlib.suppress(Exception):
            return f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
    return repr(e)[:300]


def write_one(C: list[dict], p: dict, s: dict, endpoint: str) -> dict:
    """1 本を書かせて検査する。指示文と検査は、エージェントで書かせるとき (sog_agent_jobs.py) と同じものを使う。"""
    import run_sog as RS
    import run_spa as R
    import sog_agent_jobs as J
    body = {"model": s["model"], "temperature": s["temperature"], "max_tokens": s["max_tokens"], **s["extra_body"],
            "messages": [{"role": "system", "content": R.SYS}, {"role": "user", "content": J.build_prompt(C, p)}]}
    try:
        raw, fin = RS.call(endpoint.rstrip("/") + "/chat/completions", body, TIMEOUT_S)
    except Exception as e:  # noqa: BLE001
        return {"p": p, "error": error_text(e)}
    if fin == "length":
        return {"p": p, "text": None, "note": "途中で切れた (出力の上限)", "extra": [], "raw": raw}
    text, note, extra = J.check_output(C, p, raw)
    return {"p": p, "text": text, "note": note, "extra": extra, "raw": raw}


def record(C: list[dict], p: dict, text: str, s: dict, corpus: str) -> dict:
    """採用した 1 本。列は run_sog.py・sog_agent_jobs.py の出力と同じ (コーパスの組み立てがそのまま読める)。"""
    import sog_agent_jobs as J
    docs = [C[i]["doc"] for i in p["chunks"]]
    return {"text": text, "kind": f"sog_{p['type']}", "key": key_of(p), "pid": p["pid"], "type": p["type"], "hop": p.get("hop", 1),
            "subset": p.get("subset"), "src_idxs": p["chunks"], "docs": docs, "doc": docs[0], "src_key": f"sog:{p['pid']}",
            "entities": p.get("labels") or p.get("entities"), "title": " / ".join(dict.fromkeys(J.doc_label(C[i]) for i in p["chunks"])),
            "corpus": corpus, "model": s["model"], "made_by": "sog_pipeline"}


def checked_history(gen: Path, sel: list[dict], model: str, *, resume: bool = False) -> tuple[list[dict], list[dict]]:
    """再開・出力の前に、採否の記録が今回の選定結果と対応しているかを検査する。"""
    ok = read_lines(gen / "texts.jsonl", resume=resume)
    ng = read_lines(gen / "texts.jsonl.rejected", resume=resume)
    if any(not isinstance(r, dict) or not isinstance(r.get("key"), str) for r in ok + ng):
        raise JobError("生成履歴にキーがない。生成結果を確認する。")
    if len({r["key"] for r in ok}) != len(ok):
        raise JobError("採用した生成文のキーが重複している。生成結果を確認する。")
    pairs = {key_of(p): p for p in sel}
    for row in ok + ng:
        pair = pairs.get(row.get("key"))
        if pair is None or pair["chunks"] != row.get("src_idxs"):
            raise JobError("生成文と参照元のチャンクペアが一致しない。「新規作成」から参照関係の抽出を再度実行する。")
    for row in ok:
        if row.get("model") != model or row.get("docs") != pairs[row["key"]]["docs"]:
            raise JobError("採用した生成文のモデル名または文書 ID が記録と一致しない。生成結果を確認する。")
    return ok, ng


def summarize(gen: Path, n_sel: int) -> dict:
    ok, ng = read_lines(gen / "texts.jsonl"), read_lines(gen / "texts.jsonl.rejected")
    done = {r["key"] for r in ok}
    tries = collections.Counter(r["key"] for r in ng if r["key"] not in done)
    given_up = sum(n >= MAX_REJECTS for n in tries.values())      # 書き直しても採用にならなかった組
    # 組の数: selected = accepted + rejected + untried。remaining は、次の生成で書く組 (未着手と、書き直しが残る組)
    out = {"selected": n_sel, "accepted": len(done), "rejected": len(tries), "untried": n_sel - len(done) - len(tries),
           "given_up": given_up, "remaining": n_sel - len(done) - given_up, "rejected_texts": len(ng),
           "reasons": dict(collections.Counter(r["reason"] for r in ng).most_common()),
           "tokens": Tokens().count([r["text"] for r in ok]), "updated": time.time()}
    write_json(gen / "summary.json", out)
    return out


def do_write(job: Job, a, trial: bool) -> None:
    import sog_agent_jobs  # noqa: F401  部品の不足は、生成を始める前に分かるようにする
    job.update(step="開始前チェック")
    if not 1 <= a.concurrency <= 8:
        raise JobError("同時実行数は 1〜8 とする。")
    links, C, sel = load_run(job.run)
    s = settings_of(a)
    gen = job.run / "gen" / slug(s)
    # 既存の生成結果を同じ名前で再開できるよう、保存先の命名規則は維持する。採否の記録が無ければ、エンドポイントを変えてもよい。
    if has_history(gen):
        previous = read_json(gen / "settings.json")
        if not previous:
            raise JobError("既存の生成結果に、生成条件の記録 (settings.json) がない。「新規作成」から開始する。")
        if (previous.get("endpoint") or "").rstrip("/") != a.endpoint.rstrip("/"):
            raise JobError(f"既存の生成結果と LLM エンドポイントが異なる。LLM エンドポイントを生成時の {previous.get('endpoint') or '(記録なし)'} "
                           "に変更するか、「新規作成」から開始する。")
        if any(previous.get(k) != v for k, v in s.items()):
            raise JobError("既存の生成結果と生成条件が異なる。「新規作成」から開始する。")
    ok, ng = checked_history(gen, sel, s["model"], resume=True)
    done = {r["key"] for r in ok}
    tries = collections.Counter(r["key"] for r in ng)
    check_endpoint(a.endpoint, a.model)
    gen.mkdir(parents=True, exist_ok=True)
    write_json(gen / "settings.json", {**s, "endpoint": a.endpoint, "concurrency": a.concurrency, "updated": time.time()})
    job.update(gen=gen.name)
    acc_p, rej_p = gen / "texts.jsonl", gen / "texts.jsonl.rejected"
    if trial:                                                   # まだ書いていない組から無作為に取る
        order = sel[:]
        random.Random(42).shuffle(order)
        todo = [p for p in order if key_of(p) not in done and not tries[key_of(p)]][:a.n]
        limit = 1
    else:
        todo, limit = [p for p in sel if key_of(p) not in done and tries[key_of(p)] < MAX_REJECTS], MAX_REJECTS
    cnt = {"total": len(todo), "ok": 0, "ng": 0, "failed": 0}
    job.update(step="サンプル生成" if trial else "全件生成", counts=cnt, already=len(done))
    job.log(f"対象 {len(todo):,} 件 (採用済み {len(done):,} 件)。エンドポイント {a.endpoint}、モデル {a.model}、同時実行数 {a.concurrency}")
    corpus = Path(links["input"]["src"]).name
    results: queue.Queue = queue.Queue()
    waiting, fails, inflight, trial_rows = collections.deque(todo), collections.Counter(), 0, {}
    streak, last, t0 = set(), "", time.time()                   # 1 本も書けない間に失敗した組。同じ組の失敗の繰り返しは数えない

    def send(p):
        try:
            results.put(write_one(C, p, s, a.endpoint))
        except Exception as e:  # noqa: BLE001  応答を返さずに終わると、待つ側が終わらなくなる
            results.put({"p": p, "error": f"品質チェック処理のエラー {type(e).__name__}: {e}"})

    try:
        with open(acc_p, "a", encoding="utf-8") as fa, open(rej_p, "a", encoding="utf-8") as fr:
            while (waiting or inflight) and not STOP.is_set():
                while waiting and inflight < a.concurrency:     # 応答を待つスレッドは、止めるときに待たずに捨てる (daemon)
                    threading.Thread(target=send, args=(waiting.popleft(),), daemon=True).start()
                    inflight += 1
                try:
                    r = results.get(timeout=0.5)
                except queue.Empty:
                    job.update()
                    continue
                inflight -= 1
                key = key_of(r["p"])
                if r.get("error"):
                    last = r["error"]
                    streak.add(key); fails[key] += 1
                    job.log(f"リクエスト失敗 ({key}、{fails[key]} 回目): {last}")
                    if len(streak) >= MAX_ERRORS:
                        raise JobError(f"{len(streak)} 件のリクエストが連続して失敗したため停止した。{endpoint_state(a.endpoint)}直近のエラー: {last}")
                    if fails[key] < 3:
                        waiting.append(r["p"])
                    else:
                        cnt["failed"] += 1
                    STOP.wait(ERROR_WAIT_S)
                    continue
                streak.clear()
                if r["text"] is None:
                    tries[key] += 1
                    fr.write(json.dumps({"key": key, "reason": r["note"], "extra": r["extra"], "text": r["raw"], "src_idxs": r["p"]["chunks"]},
                                        ensure_ascii=False) + "\n"); fr.flush()
                    if tries[key] < limit:
                        waiting.append(r["p"])
                    else:
                        cnt["ng"] += 1
                else:
                    fa.write(json.dumps(record(C, r["p"], r["text"], s, corpus), ensure_ascii=False) + "\n"); fa.flush()
                    cnt["ok"] += 1
                trial_rows[key] = r["note"] if r["text"] is None else None
                job.update(counts=cnt)
                if (cnt["ok"] + cnt["ng"]) % 50 == 0 and cnt["ok"] + cnt["ng"]:
                    job.log(f"採用 {cnt['ok']:,}、不採用 {cnt['ng']:,}")
    finally:                                                    # 途中で失敗しても、画面に出す本数を書いた文章に合わせる
        job.state["counts"] = cnt
        if trial and trial_rows:
            write_json(gen / "trial.json", {"keys": list(trial_rows), "ok": cnt["ok"], "ng": cnt["ng"], "seconds": round(time.time() - t0, 1), "ended": time.time()})
        total = summarize(gen, len(sel))
    job.log(f"今回: 採用 {cnt['ok']:,}、不採用 {cnt['ng']:,}、リクエスト失敗 {cnt['failed']:,}。累計: 採用 {total['accepted']:,} / 全 {len(sel):,} 件")
    if STOP.is_set():
        raise Stopped
    if cnt["failed"]:
        raise JobError(f"{cnt['failed']} 件は、リクエストが 3 回失敗したため生成できなかった。{endpoint_state(a.endpoint)}再度実行すると、該当分のみを生成する。直近のエラー: {last}")


# ---------------------------------------------------------------- 3. 学習データへの出力
def output_files(a) -> tuple[Path, Path]:
    """(出力、記録)。名前の形と、同じ名前が無いことを確かめる。"""
    if not NAME_RX.fullmatch(a.name or "") or a.name.endswith(".jsonl"):
        raise JobError("データセット名には半角英数字と . _ - だけを使用し、80 文字以内で指定する。拡張子は付けない。")
    out_dir = Path(a.data_dir).resolve() / "CPT"
    out, rec = out_dir / f"{a.name}.jsonl", out_dir / f"{a.name}.sog.json"
    if out.exists() or rec.exists():
        raise JobError(f"CPT/{a.name} は既に存在する。既存のデータは上書きしないため、別の名前を指定する。")
    return out, rec


def do_export(job: Job, a) -> None:
    job.update(step="学習データの出力")
    out, rec = output_files(a)
    links, C, sel = load_run(job.run)
    gen = job.run / "gen" / (a.gen or slug(settings_of(a)))
    if gen.parent != job.run / "gen" or not (gen / "settings.json").is_file():
        raise JobError("出力対象の生成文がない。先にサンプル生成または全件生成を実行する。")
    settings = read_json(gen / "settings.json")
    if not settings.get("model") or not settings.get("endpoint"):
        raise JobError("生成時のモデル名またはエンドポイントの記録がない。生成結果を確認する。")
    try:
        validate_extra_body(settings.get("extra_body", {}))
    except ValueError as e:
        raise JobError(f"生成結果に記録された追加のリクエスト設定が、現行の検査を満たさない。{e}現行版で再度生成する。") from None
    rows, _ = checked_history(gen, sel, settings["model"])
    if not rows:
        raise JobError("採用した生成文がない。")
    for row in rows:
        indices = row["src_idxs"]
        # 旧版は同じ節名なら別文書の末尾も渡した。影響のない旧結果だけは引き続き出力できる。
        if settings.get("context_scope") != "same_document" and any(
            i > 0 and C[i].get("part") and C[i - 1]["doc"] != C[i]["doc"]
            and C[i - 1].get("section") == C[i].get("section") for i in indices
        ):
            raise JobError("旧版の生成時に別文書の本文が含まれた可能性がある。現行版で再度生成する。")
    out.parent.mkdir(parents=True, exist_ok=True)
    total, texts = summarize(gen, len(sel)), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    meta = {"name": a.name, "created": dt.datetime.now().isoformat(timespec="seconds"), "method": "SoG (文書間の参照関係、1 ホップ、CoT)",
            "run": str(job.run.resolve()), "input": links["input"], "rules": links["rules"],
            "source": {k: links[k] for k in ("chunks", "docs", "held_docs", "source_tokens", "token_mode", "pairs", "covered")},
            "generation": settings,
            "result": {**total, "complete": total["remaining"] == 0,
                       "ratio_to_source": round(total["tokens"] / links["source_tokens"], 3)},
            "output": {"file": out.name, "rows": len(rows), "sha256": hashlib.sha256(texts.encode()).hexdigest()}}
    tmp = out.with_name(f".{a.name}.tmp")                            # 書きかけを学習の設定の候補に出さない (候補は *.jsonl)
    tmp.write_text(texts, encoding="utf-8")
    write_json(rec, meta)
    tmp.replace(out)
    job.update(export={"name": a.name, "rows": len(rows), "path": str(out)})
    job.log(f"{out} に {len(rows):,} 件を出力した。")


# ---------------------------------------------------------------- 入口
def take_lock(fh) -> bool:
    """置き場を使うのは 1 つだけにする。学習コンソールが空きを確かめる一瞬と重なることがあるので、数秒は待つ。"""
    end = time.time() + LOCK_WAIT_S
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.time() > end:
                return False
            time.sleep(0.2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("links", "trial", "generate", "export", "all"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True, help="実行フォルダ")
        if name in ("links", "all"):
            p.add_argument("--src", required=True, help="チャンク分割済みの JSONL (text と doc は必須、section と title は任意)")
            p.add_argument("--holdout", default="", help="評価用に除外する文書の一覧 (1 行 1 文書)")
        if name in ("trial", "generate", "export", "all"):
            p.add_argument("--model", default=""); p.add_argument("--extra-body", default='{"reasoning_effort": "low"}')
        if name in ("trial", "generate", "all"):
            p.add_argument("--endpoint", default="http://localhost:8000/v1"); p.add_argument("--concurrency", type=int, default=4)
        if name == "trial":
            p.add_argument("--n", type=int, default=TRIAL_N)
        if name in ("export", "all"):
            p.add_argument("--name", required=True); p.add_argument("--data-dir", required=True, help="学習コンソールのデータの格納先")
        if name == "export":
            p.add_argument("--gen", default="", help="gen/ の下のフォルダ名。省略すると --model と --extra-body から決定する")
    a = ap.parse_args(argv)
    STOP.clear(); BREAKABLE.clear()

    def on_signal(*_):
        STOP.set()
        if BREAKABLE.is_set():
            BREAKABLE.clear()
            raise Stopped

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, on_signal)
    run = Path(a.run).resolve()
    run.parent.mkdir(parents=True, exist_ok=True)
    with open(run.parent / ".lock", "w") as lock:
        if not take_lock(lock):
            reason = "ほかのジョブが実行中のため、開始しなかった。完了後に再度実行する。"
            print(reason, file=sys.stderr)
            state = read_json(run / "state.json")
            if state.get("phase") == "running" and state.get("step") == LAUNCHING:      # 画面が書いた「起動中」のままにしない
                write_json(run / "state.json", {**state, "phase": "failed", "ended": time.time(), "error": reason})
            return 3
        job = Job(run, a.action)
        steps = {"links": [do_links], "trial": [lambda j, x: do_write(j, x, True)], "generate": [lambda j, x: do_write(j, x, False)],
                 "export": [do_export], "all": [do_links, lambda j, x: do_write(j, x, False), do_export]}
        phase, code = "done", 0
        try:
            if a.action == "all":                               # 全件を書かせた後で失敗しないよう、出力の名前を先に確かめる
                a.gen = ""
                output_files(a)
            for f in steps[a.action]:
                f(job, a)
                BREAKABLE.clear()
        except Stopped:
            phase, code = "stopped", 130
            job.log("停止した。同じ設定で再度実行すると、残りの処理を再開する。")
        except JobError as e:
            phase, code, job.state["error"] = "failed", 1, str(e)
            job.log(f"失敗: {e}")
        except Exception as e:  # noqa: BLE001
            phase, code, job.state["error"] = "failed", 1, f"予期しないエラー ({type(e).__name__}: {e})。ログを確認する。"
            job.log(traceback.format_exc())
        job.state.update(phase=phase, ended=time.time())
        job.save()
    return code


if __name__ == "__main__":
    sys.exit(main())
