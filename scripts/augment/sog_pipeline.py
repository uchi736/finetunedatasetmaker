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

コマンドラインから実行するときも、学習コンソールと同じ制限の処理用コンテナで動かす (メモリ 4 GB まで、自分の利用者で実行、
links と export はネットワークなし。trial と generate は LLM エンドポイントに接続するため --network host)。
--run は学習コンソールの outputs/sog の下に置く (置き場の .lock で、学習やほかの SoG のジョブと同時に動かさないため。
outputs/sog の外に置くと、学習との排他が効かない)。

  LT=$(cd ../llm-trainer && pwd); EVAL=$LT/data/CPT/eval.jsonl     # EVAL は評価用のチャンク (学習の設定の eval_path)
  docker run --rm --memory=4g --memory-swap=4g --cpus=4 --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \\
      -v "$PWD:$PWD:ro" -v "$LT/outputs/sog:$LT/outputs/sog" -v "$LT/data/CPT:$LT/data/CPT:ro" -w "$PWD" \\
      cpt-pipeline-augment:dev python3 scripts/augment/sog_pipeline.py links --run "$LT/outputs/sog/demo" \\
      --src data/dummy_main_v3/corpus_md_fig.jsonl --holdout data/dummy_main_v3/holdout_docs.txt --eval-chunks "$EVAL"
  # 全件生成は --network host とし、links の引数の代わりに次を付ける
  #   generate --run "$LT/outputs/sog/demo" --endpoint http://localhost:8000/v1 --model qwen4-35b-a3b
  # 出力は data/CPT を書き込みできる形 (末尾の :ro を外す) でマウントし、次を付ける
  #   export --run "$LT/outputs/sog/demo" --model qwen4-35b-a3b --name sog-demo --data-dir "$LT/data"

実行フォルダ (--run) の中身:
  state.json   処理の段階と本数 (画面が読む)      worker.log  記録
  links.json   参照リンクの結果と入力のハッシュ    graph/      組 (sog_graph.py・sog_agent_jobs.py と同じ形)
  gen/<モデルと設定>/  settings.json、texts.jsonl (採用)、texts.jsonl.rejected (不採用)、failed.json (リクエストの失敗)、
               trial.json、summary.json
評価用の除外は 2 通りで、どちらも参照元にも参照先にも使用しない: 文書の一覧 (--holdout) と、評価用のチャンクと本文が
重なるチャンク (--eval-chunks。判定は holdout.py の overlap)。直前の文脈 (guards.context_block) の元のチャンクが評価用の
チャンクと重なる組も使用しない (指示文に評価用の本文が入るため)。--eval-chunks を省略すると、SPA の生成と同じ既定のファイル
(環境変数 CPT_HELDOUT、無ければ隣の llm-trainer の data/CPT/boiler_eval.jsonl) を使う。既定のファイルが無ければ照合せずに続け、
その旨を worker.log に残す。照合しないときは --no-eval-chunks を明示する。
--hold-pairs RATE を付けると、選定したチャンクペアのうち RATE (0.5 まで) の割合を生成せずに取り置く (評価用。キーは links.json の held_pairs)。
止めても、同じ指定で再度実行すると続きから作る。モデル・設定・指示文のどれかが変わると別のフォルダになり、混ざらない。
同じ生成条件でエンドポイントを切り替える場合は、新しい実行フォルダを指定する。
リクエストが 3 回失敗した組は打ち切り、ほかの組の生成が済んだ後の全件生成で再度生成する (回数は実行をまたいで数える)。
生成に使ったコード (コミット、読み込んだスクリプトの sha256、処理用イメージ) と、LLM エンドポイントが示すモデルの実体 (/models の root) は
settings.json と <name>.sog.json に残る。
トークン数は Gemma 4 12B のトークナイザで数える (場所は環境変数 SOG_TOKENIZER でも指定できる)。見つからなければ推定値とし、
その旨を worker.log と summary.json・<name>.sog.json の token_mode に残す。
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
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import guards as G  # noqa: E402
import holdout as H  # noqa: E402
import sog_links as L  # noqa: E402
from sog_options import ALLOWED, parse_extra_body, validate_extra_body  # noqa: E402

SELECTED = f"selected{L.TAG}_h1.jsonl"
AVG_TOKENS = 884          # 参照 1 ホップの文章 1 本の平均 (12/18 の試作 12 本、Gemma 4 12B のトークナイザ)。書いた後は実測に替える
TRIAL_N = 20
MAX_REJECTS = 2           # 1 つの組を書くのは 2 回まで
MAX_FAILS = 3             # 1 つの組のリクエストの失敗は、実行をまたいで 3 回まで。超えた組は打ち切り、ほかの組が済んでから再度生成する
MAX_ERRORS = 8            # 1 本も書けないまま、この数の組で要求に失敗したら止める (学習の開始などで LLM が止まったとき)
ERROR_WAIT_S = 1.0
TEMPERATURE, MAX_TOKENS, TIMEOUT_S = 0.7, 8000, 600
TOKENIZER = "shared/models/hub/models--google--gemma-4-12B-it/snapshots/*/tokenizer.json"
MEASURED, ESTIMATED = "Gemma 4 12B のトークナイザによる実測値", "推定値 (1 文字 = 0.57 トークン)"     # トークン数の数え方
TEXT_SCRIPTS = ("scripts/prompts.py", "scripts/augment/sog_agent_jobs.py", "scripts/augment/guards.py", "scripts/augment/run_spa.py")   # 指示文と検査
FAILED = "failed.json"    # gen/<モデルと設定>/ の中の、リクエストの失敗の記録 (組 → 回数と直近のエラー)
INPUTS = (("コーパス", "src", "sha256"), ("評価用の除外文書の一覧", "holdout", "holdout_sha256"),
          ("評価用のチャンクの一覧", "eval_chunks", "eval_chunks_sha256"))      # links.json の input の項目 (旧版には評価用のチャンクが無い)
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,79}")
STOP = threading.Event()
BREAKABLE = threading.Event()   # 参照関係の計算中。止めても再度実行すれば済むので、区切りを待たずに計算を打ち切る
LAUNCHING = "処理用コンテナの起動"   # 学習コンソールが起動の前に書く段階の名前
LOCK_WAIT_S = 5.0
# LLM エンドポイントに指定できるホスト (学習コンソールの sog_jobs.allowed_hosts と同じ)。生成ではコーパスの本文を送るので、
# 既定はこの機体だけとし、ほかの接続先は環境変数 SOG_ALLOWED_HOSTS (空白かカンマ区切り) に並べたものだけを許す
HOSTS_ENV, LOCAL_HOSTS = "SOG_ALLOWED_HOSTS", ("localhost", "127.0.0.1", "::1")
HOLD_MAX = 0.5                  # --hold-pairs で取り置ける割合の上限
ACTIONS = {"links": "参照関係を抽出し、生成対象のチャンクペアを選定する (ルールだけで処理し、LLM は使用しない)",
           "trial": "サンプル生成。未生成のチャンクペアから無作為に抽出して生成する (件数は --n)",
           "generate": "全件生成。残りのチャンクペアをすべて生成する。品質チェックで不採用となった場合の再生成は 1 回までとする",
           "export": "採用した生成文を <data-dir>/CPT/<name>.jsonl に出力し、生成条件を <name>.sog.json に記録する",
           "all": "links → generate → export を続けて実行する"}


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


def read_lines(path: Path, *, resume: bool = False, label: str | None = None) -> list[dict]:
    """追記で書く JSONL を読む。行は改行 (LF) だけで区切る。改行の無い最後の行は、JSON として読めれば 1 件とし、読めなければ
    書きかけとして読まない (学習コンソールの scan_rows と同じ扱い)。ファイルを変えるのは追記を再開するとき (resume) だけで、
    書きかけの行を取り除き、改行だけを欠く完全な行には改行を足す。途中の行が読めないときは止める (強制終了では起きない形の
    破損)。label は、止めるときの文に出すファイルの名前 (既定はファイル名)。"""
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
    for n, line in enumerate(data.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise JobError(f"{label or path.name} の {n} 行目を JSON として読み込めない。この行を削除してから再度実行する。"
                           "削除した行のチャンクペアは、次の生成の対象になる。") from None
    return rows


HISTORY = ("texts.jsonl", "texts.jsonl.rejected")


def has_history(gen: Path) -> bool:
    """採否の記録が 1 件でもあるか。書きかけの最後の行だけのファイルは数えない。読めない途中の行があるときは記録ありとする
    (このあとの checked_history が止める)。学習コンソールの has_history と同じ。"""
    for name in HISTORY:
        try:
            if read_lines(gen / name):
                return True
        except JobError:
            return True
    return False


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
    """トークン数。Gemma 4 12B のトークナイザがあれば実測、無ければ 1 字 0.57 トークンで見積もる。
    見積もるときは、その理由を note に入れる (呼び出し側が worker.log に書く)。
    トークナイザの場所は、path、環境変数 SOG_TOKENIZER (tokenizer.json のパス)、置き場の TOKENIZER の順に探す。"""

    def __init__(self, path=None):
        self.tok, self.mode, self.note = None, ESTIMATED, None
        path = path or os.environ.get("SOG_TOKENIZER") or None
        base = ROOT.parents[1] if len(ROOT.parents) > 1 else ROOT
        files = [Path(path)] if path else sorted(base.glob(TOKENIZER))
        if not files or not files[0].is_file():
            self.note = f"トークナイザ({path or TOKENIZER})が見つからないため、トークン数は{ESTIMATED}とする。"
            return
        try:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(files[0]))
            self.mode = MEASURED
        except Stopped:                                 # 停止の指示は握りつぶさない
            raise
        except Exception as e:  # noqa: BLE001  トークナイザが読めなくても、見積りで続ける
            self.note = f"トークナイザ {files[0].name} を読み込めない({type(e).__name__})ため、トークン数は{ESTIMATED}とする。"

    def each(self, texts: list[str]) -> list[int]:
        """1 本ずつのトークン数 (特殊トークンを含まない。コーパスの組み立ての n_tokens と同じ数え方)。"""
        if self.tok is None:
            return [int(len(t) * 0.57) for t in texts]
        return [len(e.ids) for k in range(0, len(texts), 1000)
                for e in self.tok.encode_batch(texts[k:k + 1000], add_special_tokens=False)]

    def count(self, texts: list[str]) -> int:
        return sum(self.each(texts))

    def counter(self):
        """品質チェック (sog_agent_jobs.check_output) に渡す、1 本のトークン数を返す関数。実測できないときは None
        (長さの検査は字数で行う)。"""
        if self.tok is None:
            return None
        return lambda text: self.each([text])[0]


# ---------------------------------------------------------------- 実行したコードの記録
_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def git_commit(root: Path = ROOT) -> str | None:
    """リポジトリの HEAD のコミット。処理用コンテナには git が無いので、.git の HEAD・refs・packed-refs を直接読む。
    この形で読めないとき (reftable など) だけ git を使う。リポジトリでなければ None。"""
    root = Path(root)
    with contextlib.suppress(OSError, ValueError):
        git = root / ".git"
        if git.is_file():                                   # worktree と submodule は「gitdir: <場所>」の 1 行
            line = git.read_text(encoding="utf-8").strip()
            git = (root / line.removeprefix("gitdir:").strip()).resolve() if line.startswith("gitdir:") else None
        if git is not None and git.is_dir():
            head = (git / "HEAD").read_text(encoding="utf-8").strip()
            if _SHA.fullmatch(head):                        # 特定のコミットを取り出した状態
                return head
            if head.startswith("ref:"):
                ref = head[4:].strip()
                common = git
                if (git / "commondir").is_file():           # worktree の refs は、共通のフォルダにある
                    common = (git / (git / "commondir").read_text(encoding="utf-8").strip()).resolve()
                for base in dict.fromkeys((git, common)):
                    p = base / ref
                    if p.is_file():
                        sha = p.read_text(encoding="utf-8").strip()
                        if _SHA.fullmatch(sha):
                            return sha
                if (common / "packed-refs").is_file():
                    for line in (common / "packed-refs").read_text(encoding="utf-8").splitlines():
                        sha, _, name = line.partition(" ")
                        if name.strip() == ref and _SHA.fullmatch(sha):
                            return sha
    if shutil.which("git") and (root / ".git").exists():
        with contextlib.suppress(Exception):
            r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                               env={**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)})
            if r.returncode == 0 and _SHA.fullmatch(r.stdout.strip()):
                return r.stdout.strip()
    return None


def code_info() -> dict:
    """このプロセスが使ったコード: リポジトリのコミット、scripts/ から読み込んだ .py の sha256、処理用イメージ (環境変数 SOG_IMAGE)。
    作業ツリーに未コミットの変更があっても、ファイルのハッシュをコミットの中身と比べれば分かる。
    保存先の名前 (slug) には入れない (関係の無い変更で、続きから再開できなくなるため)。"""
    files, scripts = {}, ROOT / "scripts"
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not str(f).endswith(".py"):
            continue
        p = Path(f).resolve()
        if p.is_relative_to(scripts) and p.is_file():
            with contextlib.suppress(OSError):
                files[p.relative_to(ROOT).as_posix()] = L.sha256(p)
    return {"commit": git_commit(ROOT), "files": dict(sorted(files.items())), "image": os.environ.get("SOG_IMAGE") or None}


# ---------------------------------------------------------------- 1. 参照リンクの作成と組の選択
def input_sha256(path: Path, what: str) -> str:
    try:
        return L.sha256(path)
    except OSError as e:
        raise JobError(f"{what} {path.name} を読み込めない({e.strerror or type(e).__name__})。") from None


def default_eval_chunks() -> Path:
    """--eval-chunks も --no-eval-chunks も指定しないときの評価用のチャンクの一覧。SPA の生成 (run_spa.py・build_datasets.py) と
    同じ既定で、環境変数 CPT_HELDOUT、無ければ guards.DEFAULT_HELDOUT (隣の llm-trainer の data/CPT/boiler_eval.jsonl)。"""
    return Path(os.environ.get("CPT_HELDOUT") or G.DEFAULT_HELDOUT)


def eval_chunks_of(a) -> tuple[Path | None, str]:
    """links で使う評価用のチャンクの一覧と、その決まり方 (links.json の input.eval_chunks_source)。
    given: --eval-chunks で指定した (ファイルが無ければ止める) / default: 指定が無く、既定のファイルを使う /
    default_missing: 指定が無く、既定のファイルも無い (照合しない) / none: --no-eval-chunks で照合しない。"""
    if getattr(a, "no_eval_chunks", False):
        return None, "none"
    if getattr(a, "eval_chunks", ""):
        return Path(a.eval_chunks).resolve(), "given"
    path = default_eval_chunks()
    return (path.resolve(), "default") if path.exists() else (None, "default_missing")


def eval_overlap(C: list[dict], path: Path, idx=None) -> tuple[dict[int, dict], int]:
    """評価用のチャンクと本文が重なるコーパスのチャンク {行の番号: 判定} と、評価用のチャンクの件数。判定は holdout.overlap。
    idx を渡すと、その行だけを照らす。読めない・照合に使えないときは止める (評価用のデータを外さないまま進めない)。"""
    path = Path(path)
    try:
        E = H.load_eval_texts(path)
    except OSError as e:
        raise JobError(f"評価用のチャンクの一覧 {path.name} を読み込めない({e.strerror or type(e).__name__})。") from None
    except ValueError as e:
        raise JobError(str(e) if "評価用のチャンク" in str(e) else f"評価用のチャンクの一覧を使用できない。{e}") from None
    rows = list(range(len(C))) if idx is None else sorted(idx)
    try:
        hits = H.overlap([C[i]["text"] for i in rows], E)
    except ValueError as e:
        raise JobError(f"評価用のチャンクの一覧 {path.name} を使用できない。{e}") from None
    return {rows[k]: v for k, v in hits.items()}, len(E)


def drop_chunks(C: list[dict], g: dict, skip: set[int]) -> dict:
    """参照関係の結果から、評価用のチャンクと重なるチャンク (skip) を参照元からも参照先からも外す (除外文書と同じ扱い)。
    外すのは sog_links.build (skip_chunks) が行う。ここは、その結果に外したチャンクが残らないことを保証する安全網である。"""
    if not skip:
        return g
    pairs = [p for p in g["pairs"] if p["a"] not in skip and p["b"] not in skip]
    idx = [i for i in g["idx"] if i not in skip]
    return {**g, "idx": idx, "docs": len({C[i]["doc"] for i in idx}), "pairs": pairs,
            "links": [x for x in g["links"] if x[0] not in skip and x[1] not in skip],
            "covered": len({i for p in pairs for i in (p["a"], p["b"])}),
            "unresolved": [u for u in g["unresolved"] if u["source"] not in skip]}


def context_sources(C: list[dict], i: int) -> set[int]:
    """チャンク i の指示文の「直前の文脈」(guards.context_block) に本文が入るチャンクの番号。どれも i と同じ文書の中にある。
    見出しで分けたコーパス (part あり): 節の続きのチャンクにだけ文脈を渡す。同じ節の直前のチャンク (末尾 300 字) と、
    head (節の最初の 1 文。チャンクの分割のときに節の先頭のチャンクから取る) の元の、節の先頭のチャンク。
    part の無いコーパス: 直前のチャンク (末尾 400 字) と、規定 (guards.is_regulation) では条の書き出しを取った 2 つ前までのチャンク。"""
    c = C[i]
    doc = c.get("doc")
    if "part" in c:
        if not c.get("part"):
            return set()
        sec = c.get("section")

        def same(j: int) -> bool:
            return j >= 0 and bool(doc) and bool(sec) and C[j].get("doc") == doc and C[j].get("section") == sec

        out = {i - 1} if same(i - 1) else set()
        if c.get("head"):
            j = i - 1
            while same(j) and C[j].get("part"):
                j -= 1
            if same(j):
                out.add(j)
        return out
    head, tail = G.context_for(C, i)
    out = {i - 1} if tail else set()
    if head:                            # 条の書き出しは、直前か 2 つ前のチャンクの本文の一部である
        out |= {j for j in (i - 1, i - 2) if j >= 0 and C[j].get("doc") == doc and head in C[j]["text"]}
    return out


def context_held(C: list[dict], pairs: list[dict], skip: set[int]) -> list[dict]:
    """直前の文脈の元に、評価用のチャンクと重なるチャンク (skip) があるチャンクペア。"""
    return [p for p in pairs if any(context_sources(C, i) & skip for i in (p["a"], p["b"]))]


def drop_pairs(g: dict, drop: list[dict]) -> dict:
    """参照関係の結果から、チャンクペアを外す (チャンクは対象に残る)。"""
    if not drop:
        return g
    gone = {(p["a"], p["b"]) for p in drop}
    pairs = [p for p in g["pairs"] if (p["a"], p["b"]) not in gone]
    return {**g, "pairs": pairs, "links": [x for x in g["links"] if tuple(x) not in gone and tuple(x)[::-1] not in gone],
            "covered": len({i for p in pairs for i in (p["a"], p["b"])})}


def hold_pairs(graph: Path, rate: float) -> list[dict]:
    """選定したチャンクペアのうち round(rate × 件数) 件を取り置き (生成も出力もしない)、選定ファイルから外す。
    取り置く組は、キーを並べた順から random.Random(42) で選ぶ (同じ選定なら同じ組になる)。取り置いた組をキーの順に返す。"""
    path = graph / SELECTED
    rows = [(line, json.loads(line)) for line in path.read_bytes().splitlines(keepends=True) if line.strip()]
    keys = sorted(key_of(p) for _, p in rows)
    held = set(random.Random(42).sample(keys, round(rate * len(keys)))) if rate > 0 and keys else set()
    if held:
        path.write_bytes(b"".join(line for line, p in rows if key_of(p) not in held))
    return sorted((p for _, p in rows if key_of(p) in held), key=key_of)


def do_links(job: Job, a) -> None:
    import sog_graph as SG
    rate = getattr(a, "hold_pairs", 0.0) or 0.0
    if not 0 <= rate <= HOLD_MAX:
        raise JobError(f"取り置くチャンクペアの割合は 0 以上 {HOLD_MAX} 以下とする。")
    src = Path(a.src).resolve()
    holdout = Path(a.holdout).resolve() if a.holdout else None
    ev, ev_source = eval_chunks_of(a)
    inp = {"src": str(src), "sha256": input_sha256(src, "コーパス"),
           "holdout": str(holdout) if holdout else None,
           "holdout_sha256": input_sha256(holdout, "評価用の除外文書の一覧") if holdout else None,
           "eval_chunks": str(ev) if ev else None,
           "eval_chunks_sha256": input_sha256(ev, "評価用のチャンクの一覧") if ev else None,
           "eval_chunks_source": ev_source}
    old = read_json(job.run / "links.json")
    if old:
        prev = old.get("input") or {}
        diff = [what for what, *keys in INPUTS if any(prev.get(k) != inp[k] for k in keys)]   # 旧版に無い項目は「指定なし」とみなす
        if (old.get("hold_pairs") or 0) != rate:
            diff.append("チャンクペアの取り置きの割合")
        if not diff:
            job.log("参照関係は抽出済みのため、再利用する。")
            return
        raise JobError(f"この実行フォルダでは、今回と異なる{'・'.join(diff)}で参照関係を抽出済みである。新しい実行フォルダを指定する。")
    rules = {**L.rules_info(), "sog_links_sha256": L.sha256(L.__file__)}
    if not rules["unchanged"]:
        raise JobError("参照抽出ルールのファイルが、取り込み時の内容と異なる。sog_refs のファイルを取り込み時の内容(sog_refs/SOURCE.json の sha256)に復元してから、再度実行する。")
    job.update(step="入力の確認")
    try:
        C = L.load_corpus(src)
    except ValueError as e:
        raise JobError(f"コーパスを読み込めない。{e}。") from None
    docs = {c["doc"] for c in C}
    held = L.load_holdout(holdout, docs)            # 空白や「,」を含む文書 ID も、行全体で 1 文書として読む
    unknown = sorted(held - docs)
    if holdout and len(unknown) == len(held):
        raise JobError(f"評価用の除外文書の一覧 {holdout.name} に、コーパスの文書と一致するものがない。1 行に 1 文書とし、コーパスの doc の値を記載する(例: {C[0]['doc']})。")
    if unknown:
        job.log(f"評価用の除外文書のうち {len(unknown)} 文書がコーパスに存在しない: {'、'.join(unknown[:5])}")
    if not docs - held:
        raise JobError("評価用の文書を除外すると、対象の文書がなくなる。")
    if ev_source == "default":
        job.log(f"評価用のチャンクの一覧の指定がないため、既定の {ev} を使用する。")
    elif ev_source == "default_missing":
        job.log(f"評価用のチャンクの一覧の指定がなく、既定のファイル {default_eval_chunks()} もないため、本文の重なりによる除外は行わない。")
    elif ev_source == "none":
        job.log("評価用のチャンクの一覧を使用しない指定のため、本文の重なりによる除外は行わない。")
    job.update(step="参照関係の抽出")
    if STOP.is_set():
        raise Stopped
    BREAKABLE.set()                     # 照合と抽出の間だけ、止めると計算を打ち切る (この間は何も書かない)
    try:
        hits, n_eval = eval_overlap(C, ev) if ev else ({}, 0)
        skip = frozenset(hits)
        try:
            g = L.build(C, held, skip_chunks=skip)      # 評価用のチャンクと重なるチャンクは、参照元にも参照先にも使わない
        except ValueError as e:
            raise JobError(f"参照関係を抽出できない。{e}。") from None
    finally:
        BREAKABLE.clear()
    if STOP.is_set():
        raise Stopped
    ctx = []
    if ev:
        before = len(g["pairs"])
        g = drop_chunks(C, g, skip)
        if len(g["pairs"]) != before:
            job.log(f"参照関係の抽出結果に残っていた、評価用のチャンクと重なるチャンクを含むチャンクペア {before - len(g['pairs']):,} 件を除外した。")
        ctx = context_held(C, g["pairs"], skip)     # 指示文の「直前の文脈」に評価用の本文が入る組も使わない
        g = drop_pairs(g, ctx)
        job.log(f"評価用のチャンク {n_eval:,} 件({ev.name})と本文が重なるチャンク {len(skip):,} 件"
                f"(うち除外文書のもの {sum(C[i]['doc'] in held for i in skip):,} 件)を、参照元と参照先から除外した。"
                f"重なりのある評価用のチャンクは {len({h['eval'] for h in hits.values()}):,} 件である。")
        if ctx:
            job.log(f"直前の文脈に、評価用のチャンクと重なるチャンクの本文が入るチャンクペア {len(ctx):,} 件も除外した。")
        if not skip:
            job.log("評価用のチャンクと本文が重なるチャンクはなかった。評価用のチャンクの一覧が、このコーパスに対応するものか確認する。")
        if not g["idx"]:
            raise JobError("評価用のチャンクと重なるチャンクを除外すると、対象のチャンクがなくなる。")
    job.update(step="チャンクペアの選定")
    graph = job.run / "graph"
    n = L.write_graph(graph, C, g)
    held_pairs = []
    if n:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            SG.cmd_select(argparse.Namespace(work=str(graph), hop=1, src=str(src), r=1.0, l=max(2, len(g["idx"]) // 2), max_subsets=0,
                                             seed=42, no_cc=True, tag=L.TAG))     # l は既定と同じ値。1 になると選択が終わらないので 2 以上にする
        picked = len(read_lines(graph / SELECTED))
        if picked != n:
            raise JobError(f"チャンクペアの選定件数が一致しない(抽出 {n}、選定 {picked})。")
        held_pairs = hold_pairs(graph, rate)        # 取り置いた組は選定ファイルから外す (生成・件数・出力に出ない)
        if held_pairs:
            g = drop_pairs(g, [{"a": p["chunks"][0], "b": p["chunks"][1]} for p in held_pairs])
            job.log(f"選定したチャンクペア {n:,} 件のうち {len(held_pairs):,} 件を取り置いた(生成と出力の対象にしない。キーは links.json の held_pairs)。")
    else:
        (graph / SELECTED).write_text("", encoding="utf-8")
    if STOP.is_set():
        raise Stopped
    job.update(step="トークン数の計算")
    tokens = Tokens()
    if tokens.note:
        job.log(tokens.note)
    source_tokens = tokens.count([C[i]["text"] for i in g["idx"]])
    if STOP.is_set():                   # 止めたときは links.json を書かない (再度実行すると、最初から抽出する)
        raise Stopped
    n_sel = n - len(held_pairs)
    write_json(job.run / "links.json", {
        "selected_sha256": L.sha256(graph / SELECTED),
        "input": inp, "rules": rules, "created": time.time(), "chunks": len(g["idx"]), "docs": g["docs"], "held_docs": len(docs & held),
        "held_chunks": len(skip),       # 評価用のチャンクと本文が重なり、除外したチャンク (除外文書のものを含む)
        "held_context_pairs": len(ctx),     # 直前の文脈に評価用のチャンクと重なるチャンクの本文が入るため、除外したチャンクペア
        "held_unknown": unknown, "to_held": g["to_held"],
        "hold_pairs": rate, "held_pairs": [key_of(p) for p in held_pairs],     # 取り置いた割合と組のキー (生成・出力しない)
        "source_tokens": source_tokens, "token_mode": tokens.mode, "avg_tokens": AVG_TOKENS,
        "pairs": n_sel, "covered": g["covered"], "marked": g["marked"], "document_only": g["document_only"], "external": g["external"],
        "unresolved": g["unresolved"], "code": code_info(),
        "examples": [{"from": L.label(C[p["a"]]), "to": L.label(C[p["b"]]), "quote": p["quote"]} for p in g["pairs"]]})
    job.log(f"チャンク {len(g['idx']):,}、チャンクペア {n_sel:,}、対象チャンク {g['covered']:,}、未解決の参照 {len(g['unresolved']):,}")


# ---------------------------------------------------------------- 2. 生成と検査
def script_hashes() -> dict:
    """指示文と検査のスクリプト (TEXT_SCRIPTS) の sha256。settings_of の scripts と同じ値 (run_sog.py の生成条件の記録に使う)。
    settings_of はこれを呼ばない (学習コンソールの試験が、settings_of と slug だけを取り出して処理側の原本と照合するため)。"""
    return {Path(n).name: L.sha256(ROOT / n) for n in TEXT_SCRIPTS}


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


def model_list(endpoint: str, timeout: float = 8) -> list[dict]:
    """LLM エンドポイントの /models の項目 (id と、vLLM では root・max_model_len など)。"""
    with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=timeout) as r:
        return [m for m in json.load(r)["data"] if isinstance(m, dict)]


def served_models(endpoint: str, timeout: float = 8) -> list[str]:
    return [m["id"] for m in model_list(endpoint, timeout)]


def allowed_hosts() -> set[str]:
    """LLM エンドポイントに指定できるホスト。既定はこの機体だけ (実行時に機体の外へ通信しない)。"""
    extra = re.split(r"[,\s]+", os.environ.get(HOSTS_ENV, ""))
    return set(LOCAL_HOSTS) | {h.strip("[]").lower() for h in extra if h.strip("[]")}


def endpoint_problem(endpoint: str) -> str | None:
    """LLM エンドポイントの URL の形と接続先の問題 (文は学習コンソールの sog_jobs.endpoint_problem と同じ)。"""
    if not re.match(r"https?://", endpoint or ""):
        return "LLM エンドポイントには、http:// または https:// で始まる URL を指定する。"
    try:
        host = (urllib.parse.urlsplit(endpoint).hostname or "").lower()
    except ValueError:
        host = ""
    if host not in allowed_hosts():
        return (f"LLM エンドポイントの接続先 {host or endpoint} は許可されていない。この機体の LLM(localhost)を指定するか、"
                f"学習コンソールの環境変数 {HOSTS_ENV} に接続先を追加する。")
    return None


def check_endpoint(endpoint: str, model: str) -> dict:
    """接続先が許可されていること (許可していない接続先には問い合わせもしない) と、モデルが提供されていることを確かめ、
    /models のそのモデルの項目のうち、モデルの実体を示すものを返す
    (vLLM では root がモデルの置き場、max_model_len が文脈長。ほかの LLM エンドポイントでは無いことがある)。"""
    bad = endpoint_problem(endpoint)
    if bad:
        raise JobError(bad)
    try:
        items = model_list(endpoint)
        ids = [m["id"] for m in items]
    except Exception as e:  # noqa: BLE001
        raise JobError(f"LLM エンドポイント {endpoint} が応答しない({type(e).__name__})。LLM の稼働状況を確認する。") from None
    if model not in ids:
        raise JobError(f"モデル {model} は、指定の LLM エンドポイントで提供されていない。使用できるモデル: {'、'.join(ids) or 'なし'}。")
    m = next(m for m in items if m["id"] == model)
    return {k: m[k] for k in ("id", "root", "parent", "max_model_len") if k in m}


def endpoint_alive(endpoint: str) -> bool:
    try:
        served_models(endpoint)
        return True
    except Exception:  # noqa: BLE001
        return False


def endpoint_state(endpoint: str, alive: bool | None = None) -> str:
    """要求が失敗したときに、LLM が止まっているのか、要求の側の問題かを分けて伝える。"""
    if alive is None:
        alive = endpoint_alive(endpoint)
    return ("LLM エンドポイントは応答しているため、リクエストの内容(入力の長さや設定)を確認する。" if alive
            else "LLM エンドポイントが応答しないため、LLM の稼働状況を確認する。")


def load_run(run: Path) -> tuple[dict, list[dict], list[dict]]:
    """(links.json, コーパス, 選んだ組)。組はコーパスの行の番号を指すので、入力が変わっていたら使わない。"""
    links = read_json(run / "links.json")
    if not links:
        raise JobError("参照関係が未抽出である。先に参照関係を抽出する。")
    inp = links["input"]
    src = Path(inp["src"])
    for _, key, digest in INPUTS:               # コーパス・除外文書の一覧・評価用のチャンクの一覧 (旧版の links.json には無い)
        path = Path(inp[key]) if inp.get(key) else None
        if path and not path.is_file():
            raise JobError(f"入力 {path.name} が見つからない({path})。参照関係の抽出時と同じ場所に置いてから再度実行する。")
        if path and L.sha256(path) != inp.get(digest):
            raise JobError(f"入力 {path.name} が、参照関係の抽出後に更新されている。「新規作成」から参照関係の抽出を再度実行する。")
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
    # 修正前に抽出した組でも、除外文書と評価用のチャンク (直前の文脈に入るものを含む) を生成・出力に渡さない。
    C = L.load_corpus(src)
    held = L.load_holdout(inp["holdout"], {c["doc"] for c in C})
    used = set()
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
        used.update(indices)
    if inp.get("eval_chunks"):
        context = {j for i in used for j in context_sources(C, i)}
        hits = eval_overlap(C, Path(inp["eval_chunks"]), used | context)[0]
        if hits.keys() & used:
            raise JobError("チャンクペアに、評価用のチャンクと本文が重なるチャンクが含まれている。「新規作成」から参照関係の抽出を再度実行する。")
        if hits:
            raise JobError("チャンクペアの直前の文脈に、評価用のチャンクと本文が重なるチャンクが含まれている。"
                           "「新規作成」から参照関係の抽出を再度実行する。")
    if "selected_sha256" in links and hashlib.sha256(raw).hexdigest() != links["selected_sha256"]:
        raise JobError("抽出後にチャンクペアの選定ファイルが変更された。「新規作成」から参照関係の抽出を再度実行する。")
    if keys & set(links.get("held_pairs") or ()):
        raise JobError("取り置いたチャンクペアが、生成の対象に含まれている。「新規作成」から参照関係の抽出を再度実行する。")
    return links, C, sel


def key_of(p: dict) -> str:
    return f"{p['pid']}|{p['type']}"


def error_text(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        with contextlib.suppress(Exception):
            return f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
    return repr(e)[:300]


def write_one(C: list[dict], p: dict, s: dict, endpoint: str, count_tokens=None) -> dict:
    """1 本を書かせて検査する。指示文と検査は、エージェントで書かせるとき (sog_agent_jobs.py) と同じものを使う。
    完成した応答 (finish_reason が stop で、本文がある) だけを検査に回し、それ以外は理由を付けて不採用とする (run_sog.incomplete)。
    count_tokens (1 本のトークン数を返す関数) は、トークナイザがあるときだけ渡す。検査は長さをトークン数で確かめる (無ければ字数)。"""
    import run_sog as RS
    import run_spa as R
    import sog_agent_jobs as J
    body = {"model": s["model"], "temperature": s["temperature"], "max_tokens": s["max_tokens"], **s["extra_body"],
            "messages": [{"role": "system", "content": R.SYS}, {"role": "user", "content": J.build_prompt(C, p)}]}
    try:
        res = RS.request(endpoint.rstrip("/") + "/chat/completions", body, TIMEOUT_S)
    except Exception as e:  # noqa: BLE001
        return {"p": p, "error": error_text(e)}
    info = {"finish_reason": res["finish"], "completion_tokens": res["tokens"], "seconds": res["seconds"]}
    why = RS.incomplete(res)
    if why:
        return {"p": p, "text": None, "note": why, "extra": [], "raw": res["text"], **info}
    if count_tokens is None:
        text, note, extra = J.check_output(C, p, res["text"])
    else:
        text, note, extra = J.check_output(C, p, res["text"], count_tokens=count_tokens)
    return {"p": p, "text": text, "note": note, "extra": extra, "raw": res["text"], **info}


def record(C: list[dict], p: dict, text: str, s: dict, corpus: str) -> dict:
    """採用した 1 本。列は run_sog.py・sog_agent_jobs.py の出力と同じ (コーパスの組み立てがそのまま読める)。
    sections は参照元と参照先の節 (コーパスの行の番号 src_idxs でコーパスを引かなくても、組を (文書, 節) で照らせる)。"""
    import sog_agent_jobs as J
    docs = [C[i]["doc"] for i in p["chunks"]]
    return {"text": text, "kind": f"sog_{p['type']}", "key": key_of(p), "pid": p["pid"], "type": p["type"], "hop": p.get("hop", 1),
            "subset": p.get("subset"), "src_idxs": p["chunks"], "sections": [C[i].get("section") for i in p["chunks"]],
            "docs": docs, "doc": docs[0], "src_key": f"sog:{p['pid']}",
            "entities": p.get("labels") or p.get("entities"), "title": " / ".join(dict.fromkeys(J.doc_label(C[i]) for i in p["chunks"])),
            "corpus": corpus, "model": s["model"], "made_by": "sog_pipeline"}


def checked_history(gen: Path, sel: list[dict], model: str, *, resume: bool = False) -> tuple[list[dict], list[dict]]:
    """再開・出力の前に、採否の記録が今回の選定結果と対応しているかを検査する。"""
    ok, ng = (read_lines(gen / name, resume=resume, label=f"gen/{gen.name}/{name}") for name in HISTORY)
    for name, rows in zip(HISTORY, (ok, ng)):
        if any(not isinstance(r, dict) or not isinstance(r.get("key"), str) for r in rows):
            raise JobError(f"gen/{gen.name}/{name} に、キー(key)がない行がある。該当の行を削除してから再度実行する。")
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


def failures_of(gen: Path) -> dict[str, dict]:
    """リクエストの失敗の記録 (gen/<モデルと設定>/failed.json): 組 → {count, error, updated}。count は実行をまたいだ回数。"""
    pairs = read_json(gen / FAILED).get("pairs")
    return {k: v for k, v in pairs.items() if isinstance(v, dict) and type(v.get("count")) is int} if isinstance(pairs, dict) else {}


def load_failures(gen: Path, endpoint: str) -> dict[str, dict]:
    """今回の LLM エンドポイントでの失敗の記録。別のエンドポイントの記録 (採否の記録が無いうちに切り替えた場合) は消す。"""
    v = read_json(gen / FAILED)
    if v and (v.get("endpoint") or "").rstrip("/") != endpoint.rstrip("/"):
        (gen / FAILED).unlink(missing_ok=True)
        return {}
    return failures_of(gen)


def save_failures(gen: Path, endpoint: str, failures: dict) -> None:
    if failures:
        write_json(gen / FAILED, {"endpoint": endpoint, "pairs": failures, "updated": time.time()})
    else:
        (gen / FAILED).unlink(missing_ok=True)


def summarize(gen: Path, n_sel: int, *, log=None, export: bool = False, tok: Tokens | None = None) -> dict:
    """採否の本数と、採用した生成文のトークン数を summary.json に書く。トークナイザが無ければ推定値とし、その理由を log に渡す
    (tok を渡したときは、渡した側が理由を書いている)。
    同じ採用分を実測した値は、推定値で置き換えない。出力 (export) では、実測の記録 (数え方の記録が無い旧版の記録を含む) を
    推定値で上書きしない (出力は生成結果を変えない)。"""
    ok, ng = read_lines(gen / "texts.jsonl"), read_lines(gen / "texts.jsonl.rejected")
    done = {r["key"] for r in ok}
    tries = collections.Counter(r["key"] for r in ng if r["key"] not in done)
    given_up = sum(n >= MAX_REJECTS for n in tries.values())      # 書き直しても採用にならなかった組
    # リクエストが MAX_FAILS 回失敗して打ち切った組。remaining に含む (ほかの組が済んだ後の全件生成で、再度生成する)
    failed = sum(1 for k, v in failures_of(gen).items() if v["count"] >= MAX_FAILS and k not in done and tries[k] < MAX_REJECTS)
    texts = [r["text"] for r in ok]
    digest = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    old = read_json(gen / "summary.json")
    if tok is None:
        tok = Tokens()
        if tok.note and log:
            log(tok.note)
    if tok.tok is None and old.get("token_mode") == MEASURED and old.get("tokens_sha256") == digest and isinstance(old.get("tokens"), int):
        count, mode = old["tokens"], MEASURED
    else:
        count, mode = tok.count(texts), tok.mode
    # 組の数: selected = accepted + rejected + untried。remaining は、次の生成で書く組 (未着手と、書き直しが残る組)
    out = {"selected": n_sel, "accepted": len(done), "rejected": len(tries), "untried": n_sel - len(done) - len(tries),
           "given_up": given_up, "remaining": n_sel - len(done) - given_up, "failed": failed, "rejected_texts": len(ng),
           "reasons": dict(collections.Counter(r["reason"] for r in ng).most_common()),
           "tokens": count, "token_mode": mode, "tokens_sha256": digest, "updated": time.time()}
    if export and all(old.get(k) == v for k, v in out.items() if k != "updated"):
        pass                                                    # 出力では、値が変わらなければ書かない
    elif export and mode != MEASURED and old and old.get("token_mode") != ESTIMATED:
        if log:
            log("トークナイザがなく、トークン数が推定値となるため、生成結果の summary.json は更新しない(記録済みのトークン数を残す)。")
    else:
        write_json(gen / "summary.json", out)
    return out


def do_write(job: Job, a, trial: bool) -> None:
    import run_sog  # noqa: F401  部品の不足は、生成を始める前に分かるようにする (読み込んだコードは記録に残す)
    import sog_agent_jobs  # noqa: F401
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
            raise JobError("既存の生成結果に、生成条件の記録(settings.json)がない。「新規作成」から開始する。")
        before = previous.get("endpoint")
        if not isinstance(before, str) or not before:
            raise JobError("既存の生成結果に、生成時の LLM エンドポイントの記録がない。「新規作成」から開始する。")
        if before.rstrip("/") != a.endpoint.rstrip("/"):
            raise JobError(f"既存の生成結果と LLM エンドポイントが異なる。LLM エンドポイントを生成時の {before} に変更するか、"
                           "「新規作成」から開始する。")
        if any(previous.get(k) != v for k, v in s.items()):
            raise JobError("既存の生成結果と生成条件が異なる。「新規作成」から開始する。")
    ok, ng = checked_history(gen, sel, s["model"], resume=True)
    done = {r["key"] for r in ok}
    tries = collections.Counter(r["key"] for r in ng)
    served = check_endpoint(a.endpoint, a.model)
    tokens = Tokens()                   # トークナイザがあれば、品質チェックは長さをトークン数で確かめる (無ければ字数)
    if tokens.note:
        job.log(tokens.note)
    count_tokens = tokens.counter()
    gen.mkdir(parents=True, exist_ok=True)
    # 使ったコードと提供されたモデルは記録だけに残す (保存先の名前には入れない)。同じ結果に書き足した実行ごとの記録を history に残す
    # (token_mode は、その実行の長さの検査がトークン数 (実測) か字数 (推定値) か)
    code, last_settings = code_info(), read_json(gen / "settings.json")
    entry = {"code": code, "served_model": served, "token_mode": tokens.mode}
    history = [h for h in last_settings.get("history") or [] if isinstance(h, dict)]
    if not history or history[-1] != entry:
        history = (history + [entry])[-20:]
    write_json(gen / "settings.json", {**s, "endpoint": a.endpoint, "concurrency": a.concurrency, "updated": time.time(),
                                       "code": code, "served_model": served, "history": history})
    job.update(gen=gen.name)
    acc_p, rej_p = gen / "texts.jsonl", gen / "texts.jsonl.rejected"
    failures = load_failures(gen, a.endpoint)
    keys = {key_of(p) for p in sel}
    if any(k in done or k not in keys for k in failures):       # 採用済みになった組の記録は残さない
        failures = {k: v for k, v in failures.items() if k not in done and k in keys}
        save_failures(gen, a.endpoint, failures)
    gave_up = {k for k, v in failures.items() if v["count"] >= MAX_FAILS}     # リクエストの失敗で打ち切った組
    retry = False
    if trial:                                                   # まだ書いていない組から無作為に取る
        order = sel[:]
        random.Random(42).shuffle(order)
        todo = [p for p in order if key_of(p) not in done and not tries[key_of(p)] and key_of(p) not in gave_up][:a.n]
        limit = 1
    else:
        todo, limit = [p for p in sel if key_of(p) not in done and tries[key_of(p)] < MAX_REJECTS and key_of(p) not in gave_up], MAX_REJECTS
        if not todo and gave_up:                                # ほかに生成する組が無いときだけ、打ち切った組を再度生成する
            todo = [p for p in sel if key_of(p) in gave_up and tries[key_of(p)] < MAX_REJECTS]
            retry = bool(todo)
            for p in todo:
                failures.pop(key_of(p))                         # 回数は 0 から数える (途中で止めても、次は通常の組として生成する)
            save_failures(gen, a.endpoint, failures)
    cnt = {"total": len(todo), "ok": 0, "ng": 0, "failed": 0}
    job.update(step="サンプル生成" if trial else "全件生成", counts=cnt, already=len(done))
    job.log(f"対象 {len(todo):,} 件(採用済み {len(done):,} 件)。LLM エンドポイント {a.endpoint}、モデル {a.model}、同時実行数 {a.concurrency}")
    if retry:
        job.log(f"リクエストが {MAX_FAILS} 回失敗して打ち切った {len(todo):,} 件を、再度生成する。")
    elif gave_up:
        job.log(f"リクエストが {MAX_FAILS} 回失敗して打ち切った {len(gave_up):,} 件は、ほかの組の生成が済んだ後の全件生成で再度生成する。")
    corpus = Path(links["input"]["src"]).name
    results: queue.Queue = queue.Queue()
    waiting, inflight, trial_rows = collections.deque(todo), 0, {}
    streak, last, t0 = collections.Counter(), "", time.time()  # 1 本も書けない間に失敗した組と回数。同じ組の失敗の繰り返しは 1 組と数える
    peak = {"seconds": None, "tokens": None}                    # 応答時間と出力トークン数の最大 (上限にどれだけ近いかを記録に残す)

    def send(p):
        try:
            results.put(write_one(C, p, s, a.endpoint, count_tokens))
        except Exception as e:  # noqa: BLE001  応答を返さずに終わると、待つ側が終わらなくなる
            results.put({"p": p, "error": f"品質チェック処理のエラー {type(e).__name__}: {e}"})

    def peaks() -> str:
        if peak["seconds"] is None:                             # まだ応答が無い
            return ""
        return (f"。応答時間の最大 {peak['seconds']:,.1f} 秒(上限 {TIMEOUT_S:,} 秒)"
                + (f"、出力トークン数の最大 {peak['tokens']:,}(上限 {MAX_TOKENS:,})" if peak["tokens"] is not None else ""))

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
                    streak[key] += 1
                    n = failures.get(key, {}).get("count", 0) + 1
                    failures[key] = {"count": n, "error": last[:300], "updated": time.time()}
                    job.log(f"リクエスト失敗({key}、{n} 回目): {last}")
                    if len(streak) >= MAX_ERRORS:
                        alive = endpoint_alive(a.endpoint)
                        if not alive:                           # LLM が止まったための失敗は、組の失敗に数えない
                            for k, m in streak.items():
                                if failures[k]["count"] > m:
                                    failures[k]["count"] -= m
                                else:
                                    failures.pop(k)
                        save_failures(gen, a.endpoint, failures)
                        raise JobError(f"{len(streak)} 件のリクエストが連続して失敗したため停止した。{endpoint_state(a.endpoint, alive)}直近のエラー: {last}")
                    save_failures(gen, a.endpoint, failures)
                    if n < MAX_FAILS:
                        waiting.append(r["p"])
                    else:
                        cnt["failed"] += 1
                    STOP.wait(ERROR_WAIT_S)
                    continue
                streak.clear()
                if failures.pop(key, None) is not None:         # 応答があった組は、失敗の記録を消す
                    save_failures(gen, a.endpoint, failures)
                if r.get("seconds") is not None:
                    peak["seconds"] = max(peak["seconds"] or 0.0, r["seconds"])
                if isinstance(r.get("completion_tokens"), int):
                    peak["tokens"] = max(peak["tokens"] or 0, r["completion_tokens"])
                if r["text"] is None:
                    tries[key] += 1
                    fr.write(json.dumps({"key": key, "reason": r["note"], "extra": r["extra"], "text": r["raw"], "src_idxs": r["p"]["chunks"],
                                         "finish_reason": r.get("finish_reason"), "completion_tokens": r.get("completion_tokens"),
                                         "seconds": r.get("seconds")}, ensure_ascii=False) + "\n"); fr.flush()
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
                    job.log(f"採用 {cnt['ok']:,}、不採用 {cnt['ng']:,}{peaks()}")
    finally:                                                    # 途中で失敗しても、画面に出す本数を書いた文章に合わせる
        job.state["counts"] = cnt
        if trial and trial_rows:
            write_json(gen / "trial.json", {"keys": list(trial_rows), "ok": cnt["ok"], "ng": cnt["ng"], "seconds": round(time.time() - t0, 1), "ended": time.time()})
        total = summarize(gen, len(sel), log=job.log, tok=tokens)
    job.log(f"今回: 採用 {cnt['ok']:,}、不採用 {cnt['ng']:,}、リクエスト失敗 {cnt['failed']:,}。累計: 採用 {total['accepted']:,} / 全 {len(sel):,} 件{peaks()}")
    if STOP.is_set():
        raise Stopped
    n_out = total["failed"]
    if cnt["failed"] or (n_out and not trial):
        rest = total["remaining"] - n_out
        how = (f"全件生成を再度実行すると、残りの {rest:,} 件を先に生成し、打ち切った分はその後の全件生成で再度生成する。" if rest > 0
               else "原因を確認した後に全件生成を再度実行すると、打ち切った分を再度生成する。")
        recorded = next((v.get("error", "") for v in failures.values() if v["count"] >= MAX_FAILS), "")
        raise JobError(f"{n_out:,} 件は、リクエストが {MAX_FAILS} 回失敗したため生成を打ち切った。{endpoint_state(a.endpoint)}{how}"
                       f"直近のエラー: {last or recorded}")


# ---------------------------------------------------------------- 3. 学習データへの出力
def output_files(a) -> tuple[Path, Path]:
    """(出力、記録)。名前の形と、同じ名前のデータが無いことを確かめる。記録 (.sog.json) だけが残る名前は使える
    (出力の中断で残ったもの。do_export が削除してから書く)。"""
    if not NAME_RX.fullmatch(a.name or "") or a.name.endswith(".jsonl"):
        raise JobError("データセット名には半角英数字と . _ - のみを使用し、80 文字以内で指定する。拡張子は含めない。")
    out_dir = Path(a.data_dir).resolve() / "CPT"
    out, rec = out_dir / f"{a.name}.jsonl", out_dir / f"{a.name}.sog.json"
    if out.exists():
        raise JobError(f"CPT/{a.name} は既に存在する。既存のデータは上書きしないため、別の名前を指定する。")
    return out, rec


def gen_list(run: Path) -> str:
    """gen/ の下の生成結果 (フォルダ名と採用件数)。"""
    return "、".join(f"{p.parent.name}(採用 {read_json(p.parent / 'summary.json').get('accepted', 0):,} 件)"
                    for p in sorted((run / "gen").glob("*/settings.json")))


def do_export(job: Job, a) -> None:
    job.update(step="学習データの出力")
    out, rec = output_files(a)
    links, C, sel = load_run(job.run)
    name = a.gen or (slug(settings_of(a)) if a.model else "")
    gen = job.run / "gen" / name
    if name and gen.parent == job.run / "gen" and gen.is_dir() and not (gen / "settings.json").is_file() and has_history(gen):
        raise JobError("既存の生成結果に、生成条件の記録(settings.json)がない。「新規作成」から開始する。")
    if not name or gen.parent != job.run / "gen" or not (gen / "settings.json").is_file():
        have = gen_list(job.run)
        what = (f"指定の生成結果 {a.gen} がない。" if a.gen else
                "現在の生成条件(モデル・追加のリクエスト設定・指示文と検査のスクリプト)に対応する生成結果がない。" if a.model else
                "出力する生成結果が指定されていない。")
        raise JobError(what + (f"既存の生成結果 {have}から、出力する生成結果を指定する。" if have else "先にサンプル生成または全件生成を実行する。"))
    settings = read_json(gen / "settings.json")
    if not settings.get("model") or not settings.get("endpoint"):
        raise JobError("生成時のモデル名または LLM エンドポイントの記録がない。生成結果を確認する。")
    extra = settings.get("extra_body", {})
    try:
        validate_extra_body(extra)
    except ValueError:
        items = "、".join(sorted(set(extra) - set(ALLOWED))) if isinstance(extra, dict) else ""
        raise JobError(f"この生成結果は、指定できない追加のリクエスト設定{f'({items})' if items else ''}で生成されたため、出力できない。"
                       "思考レベルを選択して再度生成する。") from None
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
    tokens = Tokens()
    if tokens.note:
        job.log(tokens.note)
    total = summarize(gen, len(sel), log=job.log, export=True, tok=tokens)
    if tokens.tok is not None:                                      # 行ごとのトークン数 (学習の max_length と照らせる)
        rows = [{**r, "n_tokens": n} for r, n in zip(rows, tokens.each([r["text"] for r in rows]))]
    texts = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    same = total["token_mode"] == links.get("token_mode")          # 数え方が違うトークン数の比は出さない
    if not same:
        job.log(f"コーパスと生成文でトークン数の数え方が異なる({links.get('token_mode')}、{total['token_mode']})ため、コーパス比は記録しない。")
    inp = links["input"]
    meta = {"name": a.name, "created": dt.datetime.now().isoformat(timespec="seconds"), "method": "SoG (文書間の参照関係、1 ホップ、CoT)",
            "run": str(job.run.resolve()), "gen": gen.name,
            # 評価用のチャンクの記録は、旧版の links.json に無くても項目を置く (学習の開始前チェックが照らす)。
            # 決まり方の記録が無い旧版で一覧があるものは、指定 (given) だけが一覧を渡せた
            "input": {**inp, "eval_chunks": inp.get("eval_chunks"), "eval_chunks_sha256": inp.get("eval_chunks_sha256"),
                      "eval_chunks_source": inp.get("eval_chunks_source") or ("given" if inp.get("eval_chunks") else None)},
            "rules": links["rules"],
            "source": {**{k: links[k] for k in ("chunks", "docs", "held_docs", "source_tokens", "token_mode", "pairs", "covered")},
                       "held_chunks": links.get("held_chunks"), "held_context_pairs": links.get("held_context_pairs"),
                       "held_pairs": len(links.get("held_pairs") or ())},
            "generation": settings, "code": code_info(),
            "result": {**total, "complete": total["remaining"] == 0,
                       "ratio_to_source": round(total["tokens"] / links["source_tokens"], 3) if same and links.get("source_tokens") else None},
            "output": {"file": out.name, "rows": len(rows), "sha256": hashlib.sha256(texts.encode()).hexdigest(),
                       "max_row_tokens": max(r["n_tokens"] for r in rows) if tokens.tok is not None else None,
                       "token_mode": tokens.mode}}
    if rec.exists() and not out.exists():                           # 前回の出力が、記録を書いた後で中断された
        rec.unlink()
        job.log(f"前回の出力の中断で残った記録 {rec.name} を削除した(対応する {out.name} がない)。")
    tmp = out.with_name(f".{a.name}.tmp")                            # 書きかけを学習の設定の候補に出さない (候補は *.jsonl)
    done = False
    try:                                # 停止の指示があれば、記録を書く前と出力を置き換える前に止め、この実行のファイルを残さない
        if STOP.is_set():
            raise Stopped
        tmp.write_text(texts, encoding="utf-8")
        if STOP.is_set():
            raise Stopped
        write_json(rec, meta)
        if STOP.is_set():
            raise Stopped
        tmp.replace(out)
        done = True
    finally:
        if not done:
            tmp.unlink(missing_ok=True)
            if not out.exists():
                rec.unlink(missing_ok=True)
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


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True, metavar="{" + ",".join(ACTIONS) + "}")
    for name, what in ACTIONS.items():
        p = sub.add_parser(name, help=what, description=what)
        p.add_argument("--run", required=True, help="実行フォルダ。学習コンソールの outputs/sog の下に置く (置き場の .lock で学習と排他にする)")
        if name in ("links", "all"):
            p.add_argument("--src", required=True, help="チャンク分割済みの JSONL (text と doc は必須、section と title は任意)")
            p.add_argument("--holdout", default="", help="評価用に除外する文書の一覧 (1 行 1 文書)。一覧の文書は、参照元にも参照先にも使用しない")
            ev = p.add_mutually_exclusive_group()
            ev.add_argument("--eval-chunks", default="", help="評価用のチャンクの JSONL (本文は text。学習の設定の eval_path と同じもの)。"
                                                              "本文が重なるコーパスのチャンクは、参照元にも参照先にも使用しない。省略すると、"
                                                              "環境変数 CPT_HELDOUT、無ければ guards.DEFAULT_HELDOUT (隣の llm-trainer の "
                                                              "data/CPT/boiler_eval.jsonl) を使う (そのファイルも無ければ照合しない)")
            ev.add_argument("--no-eval-chunks", action="store_true", help="評価用のチャンクと照合しない (本文の重なりによる除外を行わない)")
            p.add_argument("--hold-pairs", type=float, default=0.0, metavar="RATE",
                           help=f"選定したチャンクペアのうち、この割合 (0〜{HOLD_MAX}) を生成せずに取り置く (評価用。キーは links.json の "
                                "held_pairs)。既定: %(default)s (取り置かない)")
        if name in ("trial", "generate", "export", "all"):
            p.add_argument("--model", required=name != "export", default="",
                           help="LLM エンドポイントで提供されているモデル名" + ("。--gen を省略したときに、出力する生成結果を決めるのに使う" if name == "export" else ""))
            p.add_argument("--extra-body", default='{"reasoning_effort": "low"}',
                           help=f"リクエストに追加する設定 (JSON のオブジェクト。指定できる項目は {', '.join(ALLOWED)})。既定: %(default)s")
        if name in ("trial", "generate", "all"):
            p.add_argument("--endpoint", default="http://localhost:8000/v1", help="OpenAI 互換の LLM エンドポイント。既定: %(default)s")
            p.add_argument("--concurrency", type=int, default=4, help="同時実行数 (1〜8)。既定: %(default)s")
        if name == "trial":
            p.add_argument("--n", type=int, default=TRIAL_N, help="生成する件数。既定: %(default)s")
        if name in ("export", "all"):
            p.add_argument("--name", required=True, help="データセット名 (半角英数字と . _ -、80 文字以内。拡張子は含めない)")
            p.add_argument("--data-dir", required=True, help="学習コンソールのデータの格納先 (この下の CPT/ に出力する)")
        if name == "export":
            p.add_argument("--gen", default="", help="出力する生成結果 (gen/ の下のフォルダ名)。省略すると、--model・--extra-body と"
                                                     "現在の指示文・検査のスクリプトから決まるフォルダを使う。スクリプトの更新前の結果は、ここで指定する")
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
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
    # .lock は "a+" で開く ("w" で開くと、保持しているほかのジョブが書いた中身を消す)。保持している間だけ、学習コンソールが
    # どのジョブの実行か分かるよう {"run", "pid", "action", "started"} を書き、手放す前に空にする (sog_jobs.lock_owner が読む)
    with open(run.parent / ".lock", "a+", encoding="utf-8") as lock:
        if not take_lock(lock):
            reason = "ほかのジョブが実行中のため、開始しなかった。完了後に再度実行する。"
            print(reason, file=sys.stderr)
            state = read_json(run / "state.json")
            if state.get("phase") == "running" and state.get("step") == LAUNCHING:      # 画面が書いた「起動中」のままにしない
                write_json(run / "state.json", {**state, "phase": "failed", "ended": time.time(), "error": reason})
            return 3
        try:
            lock.seek(0); lock.truncate()
            lock.write(json.dumps({"run": str(run), "pid": os.getpid(), "action": a.action, "started": time.time()}, ensure_ascii=False))
            lock.flush()
            return run_job(run, a)
        finally:
            lock.seek(0); lock.truncate(); lock.flush()


def run_job(run: Path, a) -> int:
    """置き場の .lock を保持した状態で、動作を実行する。終了コードを返す。"""
    job = Job(run, a.action)
    if (run.parent.name, run.parent.parent.name) != ("sog", "outputs"):
        job.log("注意: 実行フォルダが学習コンソールの outputs/sog の下にない。この場合、学習との排他(outputs/sog/.lock)は効かない。")
    steps = {"links": [do_links], "trial": [lambda j, x: do_write(j, x, True)], "generate": [lambda j, x: do_write(j, x, False)],
             "export": [do_export], "all": [do_links, lambda j, x: do_write(j, x, False), do_export]}
    phase, code = "done", 0
    try:
        if a.action == "all":                                   # 全件を書かせた後で失敗しないよう、出力の名前を先に確かめる
            a.gen = ""
            output_files(a)
        for f in steps[a.action]:
            f(job, a)
            BREAKABLE.clear()
    except Stopped:
        phase, code = "stopped", 130
        job.log("停止した。参照関係は抽出していないため、再度実行すると最初から抽出する。" if not (job.run / "links.json").exists()
                else "停止した。同じ設定で再度実行すると、残りの処理を再開する。")
    except JobError as e:
        phase, code, job.state["error"] = "failed", 1, str(e)
        job.log(f"失敗: {e}")
    except Exception as e:  # noqa: BLE001
        phase, code, job.state["error"] = "failed", 1, f"予期しないエラー({type(e).__name__}: {e})。ログを確認する。"
        job.log(traceback.format_exc())
    job.state.update(phase=phase, ended=time.time())
    job.save()
    return code


if __name__ == "__main__":
    sys.exit(main())
