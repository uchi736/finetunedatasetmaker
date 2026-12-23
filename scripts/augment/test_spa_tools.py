#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SPA の道具 (run_spa.py・spa_agent_jobs.py・run_spa_claude.py・run_spa_passes.sh) と build_datasets.py の、
評価用のデータの除外と .env の扱いの試験 (2026-12-23)。架空のデータだけで動き、LLM と API は使わない。

  docker run ... cpt-pipeline-augment:dev python3 scripts/augment/test_spa_tools.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts")]
import run_spa as R  # noqa: E402

POOL = [chr(0x4E00 + k) for k in range(2000)]      # 漢字 2,000 字。20 字の並びが偶然に一致することは無い
DOCS = ["DS-01", "DS-02", "DS-03", "DS-04"]


def rnd(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(POOL) for _ in range(n))


def corpus(rng: random.Random | None = None) -> list[dict]:
    """架空の 4 文書 × 3 チャンク。本文は乱数の漢字。"""
    rng = rng or random.Random(0)
    return [{"doc": d, "title": f"架空の規程 {d}", "section": f"{d} > 本文 > {k}. 項{k}",
             "text": f"[{d} > 本文 > {k}. 項{k}]\n{rnd(rng, 300)}"} for d in DOCS for k in range(1, 4)]


def jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def ns(**kw) -> argparse.Namespace:
    """select_chunks に渡す指定 (SPA の道具の既定と同じ)。"""
    return argparse.Namespace(**{**dict(include_heldout=True, heldout=None, docs="", docs_exclude="", idx="", min_chars=0,
                                        include_tables=False, limit=0), **kw})


def stops(fn, *args, **kw) -> str:
    """SystemExit で止まることを確かめ、その文を返す。"""
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            fn(*args, **kw)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError(f"止まらない: {fn.__name__}{args}")


def docs_of(C: list[dict], idxs) -> list[str]:
    return sorted({C[i]["doc"] for i in idxs})


def run_main(script: Path, argv: list[str], env: dict | None = None, prelude: str = "") -> subprocess.CompletedProcess:
    """スクリプトを __main__ として動かし、.env の読み込み (dotenv.load_dotenv) の回数を最後の行に出す。
    prelude は、動かす前に実行する文 (部品の差し替えなど)。"""
    code = ("import dotenv, runpy, sys\n"
            "calls = []\n"
            "dotenv.load_dotenv = lambda *a, **k: calls.append(a) or True\n"
            f"{prelude}\n"
            f"sys.argv = {[str(script), *argv]!r}\n"
            "try:\n"
            f"    runpy.run_path({str(script)!r}, run_name='__main__')\n"
            "finally:\n"
            "    print('load_dotenv', len(calls))\n")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)


# ---------------------------------------------------------------- .env
def test_import_does_not_load_env():
    """run_spa は import で .env を読まない (SoG の処理用コンテナが import するため)。鍵を使う main の入口で読む"""
    code = ("import sys, dotenv\n"
            "calls = []\n"
            "dotenv.load_dotenv = lambda *a, **k: calls.append(a) or True\n"
            f"sys.path[:0] = [{str(HERE)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import run_spa, run_sog, sog_agent_jobs, sog_links, sog_graph, spa_agent_jobs, run_spa_claude\n"
            "print(len(calls))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "0", (r.stdout, r.stderr)
    with tempfile.TemporaryDirectory() as td:
        env = Path(td) / ".env"
        env.write_text("SPA_TEST_ENV_X=from-dotenv\n", encoding="utf-8")
        os.environ.pop("SPA_TEST_ENV_X", None)
        R.load_env(env)
        assert os.environ.pop("SPA_TEST_ENV_X") == "from-dotenv"
        # main の入口では読む (run_spa は生成の窓口と鍵、run_spa_claude は ANTHROPIC_API_KEY のため)
        src = jsonl(Path(td) / "c.jsonl", corpus())
        r = run_main(HERE / "run_spa.py", ["--src", str(src), "--out", str(Path(td) / "o.jsonl"), "--include-heldout", "--dry-run"])
        assert r.returncode == 0 and r.stdout.splitlines()[-1] == "load_dotenv 1" and "対象 12" in r.stdout, (r.stdout, r.stderr)
        r = run_main(HERE / "run_spa_claude.py", ["--src", str(src), "--out", str(Path(td) / "o.jsonl"), "--templates", "qa_ct",
                                                  "--max-usd", "1", "--dry-run"], env={**os.environ, "ANTHROPIC_API_KEY": "test-dummy"})
        assert r.returncode == 0 and r.stdout.splitlines()[-1] == "load_dotenv 1" and "送る 12 件" in r.stdout, (r.stdout, r.stderr)


# ---------------------------------------------------------------- 評価用の除外文書
def test_doc_exclusion():
    """除外一覧は holdout.read_doc_list で読む (BOM・# の注記・区切り)。全文書を覆う・空・一致しない一覧では止める
    (従来は除外後の文書の一覧が空になると、全文書が対象になった)"""
    C = corpus()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "held.txt"
        for text in ("DS-01\nDS-03\n", "\ufeffDS-01 DS-03\n", "# 評価用\n  # 注記\nDS-01  # 行末の注記\n\nDS-03\n", "DS-01,DS-03\n"):
            p.write_text(text, encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                keep, skipped = R.select_chunks(C, ns(docs_exclude=str(p)))
            assert docs_of(C, keep) == ["DS-02", "DS-04"] and skipped["評価用の除外文書"] == 6, (text, docs_of(C, keep), skipped)
            assert not err.getvalue(), err.getvalue()                         # 注記の行を文書 ID として警告しない
        cases = {"DS-01\nDS-02\nDS-03\nDS-04\n": "対象の文書がなくなる", "DS-01 DS-02 DS-03 DS-04 DS-99\n": "対象の文書がなくなる",
                 "": "文書 ID がない", "\ufeff\n": "文書 ID がない", "# 注記だけ\n\n": "文書 ID がない",
                 "DS-1\n": "一致するものがない", "ＤＳ－０１\n": "一致するものがない", "DS-01#評価用\n": "一致するものがない"}
        for text, msg in cases.items():
            p.write_text(text, encoding="utf-8")
            got = stops(R.select_chunks, C, ns(docs_exclude=str(p)))
            assert msg in got, (text, got)
        assert "読み込めない" in stops(R.select_chunks, C, ns(docs_exclude=str(Path(td) / "nai.txt")))
        assert "読み込めない" in stops(R.select_chunks, C, ns(docs_exclude=td))           # フォルダ
        p.write_bytes("DS-01\n評価用\n".encode("cp932"))
        assert "UTF-8" in stops(R.select_chunks, C, ns(docs_exclude=str(p)))
        # 一部が一致しないときは警告して続ける
        p.write_text("DS-01\nDS-99\n", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            keep, _ = R.select_chunks(C, ns(docs_exclude=str(p)))
        assert docs_of(C, keep) == ["DS-02", "DS-03", "DS-04"] and "DS-99" in err.getvalue(), err.getvalue()
        # 「,」だけの --docs を、絞り込みなし (全文書) として扱わない
        assert "文書 ID がない" in stops(R.select_chunks, C, ns(docs=" , "))
        assert docs_of(C, R.select_chunks(C, ns(docs="DS-02,DS-04"))[0]) == ["DS-02", "DS-04"]


# ---------------------------------------------------------------- 評価用のチャンク
def test_heldout_chunks():
    """評価用のチャンクの除外は holdout.overlap: 評価用の本文が 2 つのチャンクに分かれて入っても、大きいチャンクの一部に
    入っても外れる。一覧が無い・読めないときは止める (--include-heldout なら読まない)"""
    rng = random.Random(1)
    E = [rnd(rng, 200), rnd(rng, 150)]
    C = corpus(rng)
    C[1]["text"] += E[0][:100]                                              # 2 つのチャンクに分かれて入る
    C[2]["text"] = "[DS-01 > 本文 > 3. 項3]\n" + E[0][100:] + rnd(rng, 300)
    C[7]["text"] += E[1]                                                    # 大きいチャンクの一部 (チャンクの側の割合は 0.5 未満)
    with tempfile.TemporaryDirectory() as td:
        ev = jsonl(Path(td) / "eval.jsonl", [{"text": f"[DS-01 > 本文 > 2. 項2]\n{E[0]}"}, {"text": E[1]}])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            keep, skipped = R.select_chunks(C, ns(include_heldout=False, heldout=str(ev)))
        assert set(range(len(C))) - set(keep) == {1, 2, 7} and skipped["取り置き"] == 3, (keep, skipped)
        assert "本文が重なるチャンク: 3" in out.getvalue(), out.getvalue()
        os.environ["CPT_HELDOUT"] = str(ev)                                 # --heldout が無いときは環境変数
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                assert R.select_chunks(C, ns(include_heldout=False, heldout=""))[0] == keep
        finally:
            del os.environ["CPT_HELDOUT"]
        msg = stops(R.select_chunks, C, ns(include_heldout=False, heldout=str(Path(td) / "nai.jsonl")))
        assert "読み込めない" in msg and "--include-heldout" in msg, msg
        assert R.select_chunks(C, ns(include_heldout=True, heldout=str(Path(td) / "nai.jsonl")))[0] == list(range(len(C)))
        bad = Path(td) / "bad.jsonl"
        bad.write_text('{"text": "' + E[1] + '"}\n{壊れた行\n', encoding="utf-8")
        assert "2 行目" in stops(R.select_chunks, C, ns(include_heldout=False, heldout=str(bad)))
        # コマンドも、一覧が無ければ止まる (従来は黙って何も外さなかった)
        src = jsonl(Path(td) / "c.jsonl", C)
        r = subprocess.run([sys.executable, str(HERE / "run_spa.py"), "--src", str(src), "--out", str(Path(td) / "o.jsonl"),
                            "--heldout", str(Path(td) / "nai.jsonl"), "--dry-run"], capture_output=True, text=True)
        assert r.returncode != 0 and "--include-heldout" in r.stderr and "Traceback" not in r.stderr, r.stderr
        r = subprocess.run([sys.executable, str(HERE / "run_spa.py"), "--src", str(src), "--out", str(Path(td) / "o.jsonl"),
                            "--heldout", str(ev), "--dry-run"], capture_output=True, text=True)
        assert r.returncode == 0 and "対象 9 " in r.stdout and "'取り置き': 3" in r.stdout, (r.stdout, r.stderr)


# ---------------------------------------------------------------- SPA の道具
def test_agent_jobs_make():
    """spa_agent_jobs make: 除外一覧の文書を仕事にしない。全文書を覆う一覧では止める。抜き取りの鍵でも除外文書は外す"""
    C = corpus()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); src = jsonl(d / "c.jsonl", C); held = d / "held.txt"

        def make(run: Path, *extra: str) -> tuple[subprocess.CompletedProcess, set[int]]:
            r = subprocess.run([sys.executable, str(HERE / "spa_agent_jobs.py"), "make", "--run", str(run), "--src", str(src),
                                "--per-job", "20", *extra], capture_output=True, text=True)
            jobs = "".join(f.read_text(encoding="utf-8") for f in (run / "jobs").glob("job_*.md"))
            return r, {int(x) for x in re.findall(r"^## チャンク (\d+) ", jobs, re.M)}

        held.write_text("DS-01\nDS-02\nDS-03\nDS-04\n", encoding="utf-8")
        r, got = make(d / "r1", "--docs-exclude", str(held))
        assert r.returncode != 0 and "対象の文書がなくなる" in r.stderr and not (d / "r1").exists(), r.stderr
        held.write_text("\ufeffDS-01 DS-03\n", encoding="utf-8")                # BOM 付きでも先頭の文書を外す
        r, got = make(d / "r2", "--docs-exclude", str(held))
        assert r.returncode == 0 and docs_of(C, got) == ["DS-02", "DS-04"] and len(got) == 6, (r.stderr, got)
        keys = d / "keys.json"
        keys.write_text(json.dumps([f"{i}|qa_ct|0" for i in (0, 3, 6, 9)]), encoding="utf-8")
        r, got = make(d / "r3", "--idx-from-keys", str(keys), "--docs-exclude", str(held))
        assert r.returncode == 0 and got == {3, 9}, (r.stdout, r.stderr, got)
        r, got = make(d / "r4", "--idx-from-keys", str(keys))                  # 除外一覧が無ければ従来どおり
        assert r.returncode == 0 and got == {0, 3, 6, 9}, (r.stdout, r.stderr, got)


def test_claude_jobs():
    """run_spa_claude: 除外一覧の文書を送らない。全文書を覆う一覧では、API を使う前に止める"""
    import run_spa_claude as RC
    C = corpus()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); held = d / "held.txt"
        a = argparse.Namespace(keys_file="", docs_exclude=str(held), min_chars=0, include_tables=False, limit=0,
                               templates="qa_ct", samples=1, sample_from=0)
        held.write_text("# 評価用\nDS-01\nDS-03  # 注記\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            jobs = RC.make_jobs(C, a)
        assert docs_of(C, [j["idx"] for j in jobs]) == ["DS-02", "DS-04"] and len(jobs) == 6, jobs
        keys = d / "keys.json"
        keys.write_text(json.dumps({"x": {"key": "0|qa_ct|0"}, "y": {"key": "3|qa_ct|0"}}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            jobs = RC.make_jobs(C, argparse.Namespace(**{**vars(a), "keys_file": str(keys)}))
        assert [j["key"] for j in jobs] == ["3|qa_ct|0"], jobs
        held.write_text("DS-01\nDS-02\nDS-03\nDS-04\n", encoding="utf-8")
        assert "対象の文書がなくなる" in stops(RC.make_jobs, C, a)
        # コマンドは、API の部品 (anthropic) を読み込む前に止まる。読み込めば失敗するようにして確かめる
        src = jsonl(d / "c.jsonl", C)
        r = run_main(HERE / "run_spa_claude.py", ["--src", str(src), "--out", str(d / "o.jsonl"), "--docs-exclude", str(held),
                                                  "--max-usd", "1"], prelude="sys.modules['anthropic'] = None")
        assert r.returncode != 0 and "対象の文書がなくなる" in r.stderr and "Traceback" not in r.stderr, r.stderr


# run_spa_passes.sh の試験に使う run_spa.py の代役: 本物の部品をそのまま使い、生成 (main_async) だけを、対象の文書の記録に替える
STUB = '''import importlib.util, json, os
spec = importlib.util.spec_from_file_location("run_spa_real", {real!r})
real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(real)
load_chunks, excluded_docs = real.load_chunks, real.excluded_docs
if __name__ == "__main__":
    async def record(args):
        C = real.load_chunks(args.src)
        keep, _ = real.select_chunks(C, args)
        with open(os.environ["PASSES_LOG"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"samples": args.samples, "docs": sorted({{C[i]["doc"] for i in keep}})}}) + "\\n")
    real.main_async = record
    real.main()
'''


def test_passes_sh():
    """run_spa_passes.sh: 除外一覧を run_spa.py にそのまま渡す。SRC の空行・BOM 付きの一覧でも正しく外す。
    一覧が全文書を覆う・空・一致しない・読めないときは、1 回目の前に止める"""
    C = corpus()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); aug = d / "scripts" / "augment"; aug.mkdir(parents=True)
        (aug / "run_spa_passes.sh").write_bytes((HERE / "run_spa_passes.sh").read_bytes())
        (aug / "run_spa.py").write_text(STUB.format(real=str(HERE / "run_spa.py")), encoding="utf-8")
        lines = [json.dumps(c, ensure_ascii=False) for c in C]
        src = d / "c.jsonl"
        src.write_text("\n".join(lines[:6]) + "\n\n" + "\n".join(lines[6:]) + "\n", encoding="utf-8")   # 途中に空行
        held, log = d / "held.txt", d / "log.jsonl"

        def passes(**env: str) -> subprocess.CompletedProcess:
            e = {**os.environ, "SRC": str(src), "OUT": str(d / "out.jsonl"), "FROM": "1", "TO": "2", "PASSES_LOG": str(log), **env}
            return subprocess.run(["bash", "scripts/augment/run_spa_passes.sh"], capture_output=True, text=True, env=e, cwd=d)

        held.write_text("\ufeffDS-01\n# 注記\nDS-03  # 評価用\n", encoding="utf-8")
        r = passes(DOCS_EXCLUDE=str(held))
        rows = [json.loads(l) for l in open(log, encoding="utf-8")] if log.exists() else []
        assert r.returncode == 0 and [x["samples"] for x in rows] == [1, 2], (r.stdout, r.stderr, rows)
        assert all(x["docs"] == ["DS-02", "DS-04"] for x in rows) and "異常終了" not in r.stdout, rows
        log.unlink()
        for text in ("DS-01\nDS-02\nDS-03\nDS-04\n", "", "# 注記だけ\n", "ＤＳ－０１\n"):
            held.write_text(text, encoding="utf-8")
            r = passes(DOCS_EXCLUDE=str(held))
            assert r.returncode == 1 and not log.exists() and "始めない" in r.stderr, (text, r.stdout, r.stderr)
        for path in (d / "nai.txt", d):                                     # 無い・フォルダ
            r = passes(DOCS_EXCLUDE=str(path))
            assert r.returncode == 1 and not log.exists() and "始めない" in r.stderr, r.stderr
        held.write_text("DS-01\n", encoding="utf-8")
        r = passes(DOCS_EXCLUDE=str(held), SRC=str(d / "nai.jsonl"))         # 元のチャンクが読めないときも始めない
        assert r.returncode == 1 and not log.exists(), r.stderr
        r = passes()                                                        # 除外一覧を渡さなければ、従来どおり全文書
        rows = [json.loads(l) for l in open(log, encoding="utf-8")] if log.exists() else []
        assert r.returncode == 0 and len(rows) == 2 and all(x["docs"] == DOCS for x in rows), (r.stdout, r.stderr, rows)


# ---------------------------------------------------------------- build_datasets.py
def test_build_datasets_exclusion():
    """build_datasets: 評価用のチャンクと重なる原文とその書き換え、本文が重なる書き換えと知識グラフの文を外す。一覧が無ければ止める"""
    import build_datasets as B
    rng = random.Random(2)
    E = rnd(rng, 200)
    C = corpus(rng)
    C[1]["text"] += E[:100]
    C[2]["text"] = "[DS-01 > 本文 > 3. 項3]\n" + E[100:] + rnd(rng, 300)
    original = [{"text": c["text"], "kind": "original", "source": "", "src_idx": i} for i, c in enumerate(C)]
    spa = [{"text": rnd(rng, 200), "kind": "spa_qa_ct", "source": "", "src_idx": i} for i in range(len(C))]
    spa[5]["text"] += E[20:120]                     # 外さないチャンクの書き換えに、評価用の本文が 100 字そのまま入った
    graph = [{"text": rnd(rng, 200), "kind": "graph", "source": ""} for _ in range(3)]
    graph[0]["text"] = E[:80] + graph[0]["text"]    # 出典の番号を持たない文
    o2, s2, rest, n = B.exclude_heldout(C, [E], original, spa, {"知識グラフ": graph, "辞書": []})
    assert [r["src_idx"] for r in o2] == [i for i in range(len(C)) if i not in (1, 2)], n
    assert [r["src_idx"] for r in s2] == [i for i in range(len(C)) if i not in (1, 2, 5)], n
    assert rest == {"知識グラフ": graph[1:], "辞書": []}, n
    assert n == {"取り置きのチャンク": 2, "原文": 2, "SPA (出典)": 2, "SPA (本文)": 1, "知識グラフ": 1, "辞書": 0}, n
    with tempfile.TemporaryDirectory() as td:
        msg = stops(B.load_heldout, str(Path(td) / "nai.jsonl"))
        assert "読み込めない" in msg and "--include-heldout" in msg, msg
        ev = jsonl(Path(td) / "eval.jsonl", [{"text": E}])
        os.environ["CPT_HELDOUT"] = str(ev)
        try:
            assert B.load_heldout("") == (str(ev), [E])
        finally:
            del os.environ["CPT_HELDOUT"]
        # コマンド: 一覧が無ければ、読み込みと書き出しの前に止まる
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_datasets.py"), "--heldout", str(Path(td) / "nai.jsonl"),
                            "--corpus", str(Path(td) / "nai_corpus.jsonl")], capture_output=True, text=True)
        assert r.returncode != 0 and "--include-heldout" in r.stderr and "Traceback" not in r.stderr, r.stderr


# ---------------------------------------------------------------- 処理用イメージ
def test_worker_image_lock():
    """Dockerfile.augment はリポジトリの中の lock だけで作れる (外の requirements を使わない)。lock は全部 == で固定し、重複が無い"""
    names: dict[str, str] = {}
    for line in (ROOT / "docker" / "requirements-augment.lock").read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.+!-]*)", s)
        assert m, line
        key = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        assert key not in names, f"重複: {line}"
        names[key] = m.group(2)
    for pkg in ("numpy", "tokenizers", "python-dotenv", "torch", "openai", "anthropic"):
        assert pkg in names, pkg
    df = (ROOT / "docker" / "Dockerfile.augment").read_text(encoding="utf-8")
    assert "COPY requirements-augment.lock" in df and "--no-deps -r /tmp/requirements-augment.lock" in df
    assert "--from=rag" not in df and "build-context" not in df
    assert re.search(r"^FROM python:3\.11\.\d+-slim", df, re.M), "ベースの Python の版を固定する"
    assert f"torch=={names['torch']}" in df, "torch の版は lock と同じ"


if __name__ == "__main__":
    tests = [test_import_does_not_load_env, test_doc_exclusion, test_heldout_chunks, test_agent_jobs_make, test_claude_jobs,
             test_passes_sh, test_build_datasets_exclusion, test_worker_image_lock]
    only = set(sys.argv[1:])
    for fn in tests:
        if only and fn.__name__ not in only:
            continue
        fn()
        print(f"OK {fn.__name__}", flush=True)
    print(f"{len(only) if only else len(tests)} 件の試験が通った")
