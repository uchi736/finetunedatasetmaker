#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の参照リンク (sog_links.py) と一括実行 (sog_pipeline.py) の試験 (2026-12-20)。

架空の小さなコーパスと偽物の LLM の窓口で動かす。本物の LLM には要求しない。
  docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" \\
      cpt-pipeline-augment:dev python3 scripts/augment/test_sog_pipeline.py
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import http.server
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guards as G  # noqa: E402
import sog_links as L  # noqa: E402
import sog_pipeline as P  # noqa: E402

P.ERROR_WAIT_S, P.LOCK_WAIT_S = 0.01, 0.5
P.TOKENIZER = "no-such-folder/tokenizer.json"     # 置き場にトークナイザがあっても、無い場合として動かす (実測は Measured で試す)
os.environ.pop("SOG_TOKENIZER", None)
os.environ.pop("SOG_ALLOWED_HOSTS", None)
# 評価用のチャンクの既定 (--eval-chunks の省略時) は、隣の llm-trainer にファイルがあっても使わない (既定は test_default_eval_chunks で試す)。
# 子プロセスで動かす試験にも効くよう、環境変数で指定する
os.environ["CPT_HELDOUT"] = str(HERE / "no-such-folder" / "eval.jsonl")
KANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"


# ---------------------------------------------------------------- 部品
def corpus(n=12, fmt="AB-{:03d}", tail="の 2 による"):
    """n 文書 × 3 節。各文書の 1 節が、次の文書の 2 節を参照する。"""
    C, name = [], [fmt.format(101 + i) for i in range(n)]
    for i, d in enumerate(name):
        for k, t in ((1, "適用範囲"), (2, "許容値"), (3, "記録")):
            body = {1: f"本規程の許容値は、{name[(i + 1) % n]} {tail}。", 2: f"許容値は {20 + i} mm とする。", 3: "記録は 5 年間保管する。"}[k]
            C.append({"doc": d, "title": d, "section": f"{d} > 規程{i} > {k}. {t}", "source": "test", "part": 0,
                      "text": f"[{d} > 規程{i} > {k}. {t}]\n{k}. {t}\n\n{body}"})
    return C


def with_bodies(C, seed=7):
    """各チャンクの本文に、ほかと重ならない 40 字を足す (評価用のチャンクとの重なりは、20 字の並びで照らすため)。"""
    rnd = random.Random(seed)
    return [{**c, "text": c["text"] + "\n" + "".join(rnd.choice(KANA) for _ in range(40))} for c in C]


def write_rows(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return Path(path)


def worker_log(s):
    return (s.run / "worker.log").read_text(encoding="utf-8")


class Measured(P.Tokens):
    """実測のトークナイザの代わり (1 字 = 1 トークン)。"""

    def __init__(self, path=None):
        self.tok, self.mode, self.note = object(), P.MEASURED, None

    def each(self, texts):
        return [len(t) for t in texts]


class Heavy(Measured):
    """1 字を 30 トークンと数えるトークナイザの代わり (長さの検査を、字数ではなくトークン数で行うことを確かめる)。"""

    def each(self, texts):
        return [len(t) * 30 for t in texts]


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def env(**kw):
    """環境変数を一時的に変える (None は削除)。"""
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def fake_module(name, value):
    """sys.modules の name を value に差し替える (import name が value を返す)。"""
    old = sys.modules.get(name)
    sys.modules[name] = value
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


def marked(text, others=("AB-101", "AB-102")):
    """文書 AB-103 の本文 text を、ほかの文書の目録と一緒に読み替えた結果。"""
    C = [{"doc": d, "section": f"{d} > 名 > {k}. 節", "text": f"[{d} > 名 > {k}. 節]\n{k}. 節\n\n本文。"} for d in others for k in (1, 2, 3)]
    C.append({"doc": "AB-103", "section": "AB-103 > 名 > 1. 節", "text": f"[AB-103 > 名 > 1. 節]\n{text}"})
    rows, _ = L.mark_sections(L.to_rows(C, list(range(len(C)))))
    return rows[-1]["text"].split("\n", 1)[1]


class Fake:
    """偽物の OpenAI 互換の窓口。behave(文書の組, 何回目か) が返す値で応答を変える。
      ok 正常 / bad 検査で不採用になる本文 / length 出力の上限で切れた / 500 HTTP 500 / hang 応答を返さない (窓口を閉じるまで待つ)
      abort finish_reason が abort / none finish_reason が無い / think 本文が無く思考 (reasoning_content) だけ / empty 本文も思考も無い"""

    def __init__(self, behave=lambda docs, n: "ok", delay=0.0, host="127.0.0.1"):
        self.calls, self.peak, self.now, self.gets, lock, fake = collections.Counter(), 0, 0, 0, threading.Lock(), self
        self.release = threading.Event()

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, code, value):
                data = json.dumps(value).encode()
                self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                with lock:
                    fake.gets += 1
                self.reply(200, {"data": [{"id": "fake", "root": "models/fake-weights", "max_model_len": 32768, "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                docs = tuple(re.findall(r"^## 断片 \d+ \(文書: (\S+)", body["messages"][1]["content"], re.M))
                with lock:
                    fake.calls[docs] += 1; n = fake.calls[docs]; fake.now += 1; fake.peak = max(fake.peak, fake.now)
                try:
                    time.sleep(delay)
                    how = behave(docs, n)
                    if how == "500":
                        return self.reply(500, {"error": "stop"})
                    if how == "hang":                                       # 応答しない (要求の側が時間切れにするか、窓口を閉じるまで)
                        fake.release.wait(60)
                        return
                    a, b = docs
                    text = (f"{a} は、許容値を {b} に定めたとおりとしている。{b} は許容値を定める規程である。\n\n"
                            f"問: {a} の許容値はどの規程によるか。\n推論:\n1. {a} は {b} を参照する。\n答え: {b} による。")
                    if how == "bad":
                        text = text.replace(b, "別の規程")
                    message = {"think": {"content": None, "reasoning_content": "考えている途中で終わった。"}, "empty": {"content": ""}}.get(how, {"content": text})
                    finish = {"length": "length", "abort": "abort", "none": None}.get(how, "stop")
                    self.reply(200, {"choices": [{"message": message, "finish_reason": finish}], "usage": {"completion_tokens": len(text)}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with lock:
                        fake.now -= 1

        self.srv = http.server.ThreadingHTTPServer((host, 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://{host}:{self.srv.server_port}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release.set(); self.srv.shutdown(); self.srv.server_close()


class Space:
    """一時フォルダの中の、入力・実行フォルダ・データ置き場。"""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.src, self.run, self.data = d / "c.jsonl", d / "runs" / "r1", d / "data"
        self.put(corpus())
        return self

    def put(self, C):
        self.src.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in C), encoding="utf-8")

    def __exit__(self, *_):
        self.tmp.cleanup()

    def go(self, action, url=None, **kw):
        args = [action, "--run", str(self.run)]
        if action in ("links", "all"):
            args += ["--src", str(self.src)]
        if url:
            args += ["--endpoint", url, "--model", "fake"]
        if action in ("export", "all"):
            args += ["--data-dir", str(self.data)]
        for k, v in kw.items():
            args += ["--" + k.replace("_", "-")] + ([] if v is True else [str(v)])      # True は値の無い指定 (--no-eval-chunks)
        return P.main(args), P.read_json(self.run / "state.json")

    def gen(self):
        return next((self.run / "gen").iterdir())

    def keys(self, name="texts.jsonl"):
        return [json.loads(l)["key"] for l in open(self.gen() / name, encoding="utf-8")]


# ---------------------------------------------------------------- 参照リンク
def test_copy_is_unchanged():
    info = L.rules_info()
    assert info["unchanged"], "写した規則のファイルが書き換わっている"
    origin = HERE.parents[3] / "llm-graph-builder/backend/src/chunk_reference_rules.py"
    if origin.exists() and L.sha256(origin) != info["sha256"]:
        print("  (写した元のファイルは更新されている。取り込むときは score_sog_links.py で採点する)")


def test_mark_sections():
    for src, want in {
        "AB-101 の 2 による。": "AB-101 の 2 項 による。",
        "AB-101 の 2 に従う。AB-102 の 3 を適用する。": "AB-101 の 2 項 に従う。AB-102 の 3 項 を適用する。",
        "AB-101の2による。": "AB-101の2 項による。",
        "AB-101 の 2 及び 3 による。": "AB-101 の 2 及び 3 項 による。",
        "AB-101 の 1 から 3 までによる。": "AB-101 の 1 から 3 項 までによる。",
        "| 圧力 | AB-101 の 2 |": "| 圧力 | AB-101 の 2 項 |",
        "ＡＢ－１０１ の ２ による。": "ＡＢ－１０１ の ２ 項 による。",
        "AB-101（甲規程）の 2 による。": "AB-101（甲規程）の 2 項 による。",
        "AB-101「甲規程」の 2 による。": "AB-101「甲規程」の 2 項 による。",
        "AB-101 の 2（許容値）による。": "AB-101 の 2 項（許容値）による。",
        "AB-101 の 2 及び 3.1 による。": "AB-101 の 2 項 及び 3.1 による。",
    }.items():
        assert marked(src) == want, (src, marked(src))
    for same in ("AB-101 の 2 項による。", "AB-101 の 2.1 による。", "AB-101 の 2 件の指摘。", "AB-101 の 3 か所を直す。", "AB-101 の 5 年ごとの見直し。",
                 "AB-101 の 20 mm 以上。", "AB-101 による。", "ZZ-999 の 2 による。", "AB-101 の 2 章による。", "JIS B 8265 の 5 による。",
                 "AB-101 の 5 から 10 mm 増しとする。", "AB-101 の 1 から 3 年ごとの見直し。", "AB-101 の 2、3 倍とする。", "AB-101 の 2 又は 3 倍とする。",
                 "AB-101 の 3、4 か所を直す。", "AB-101 の 5 と 10 の間とする。"):
        assert marked(same) == same, (same, marked(same))


def test_links_do_not_depend_on_number_format():
    """文書番号の書き方が違っても、設定なしで読める。"""
    for fmt in ("AB-{:03d}", "QMS-P-{:03d}", "SDB-G{:03d}", "HR{:03d}"):
        C = corpus(6, fmt)
        g = L.build(C)
        assert len(g["pairs"]) == 6, (fmt, len(g["pairs"]))
        assert all(C[p["a"]]["section"].endswith("1. 適用範囲") and C[p["b"]]["section"].endswith("2. 許容値") for p in g["pairs"]), fmt
        assert g["covered"] == 12 and not g["unresolved"]


def test_title_is_used_as_document_name():
    """doc が管理用の名前で、規程名が title にあるコーパス。"""
    def make(titles):
        C = []
        for k, t in enumerate(titles):
            other = titles[(k + 1) % len(titles)]
            for n in (1, 2):
                C.append({"doc": f"{k:02d}_x", "title": t, "section": f"{t} > 第{n}条", "text": f"[{t} > 第{n}条]\n第{n}条\n{other}第2条の規定による。"})
        return C
    C = make(["甲種設備規則", "乙種容器 1.2 版/改 構造規格"])
    g = L.build(C)
    assert {(C[p["a"]]["doc"], p["b"]) for p in g["pairs"]} >= {("00_x", 3)}, g["pairs"]
    assert L.label(C[1]) == "甲種設備規則 の 第2条"
    assert L.doc_names([{"doc": "a", "title": "同じ"}, {"doc": "b", "title": "同じ"}, {"doc": "c"}]) == {"a": "a", "b": "b", "c": "c"}


def test_number_and_title_in_separate_fields():
    """doc が文書番号、title が規程名のコーパス。番号を規則に渡さないと、参照先の番号が自分の番号と取り違えられる。"""
    C = corpus(8)
    for c in C:
        c["title"] = c["section"].split(" > ")[1] + "の取扱基準"
    g = L.build(C)
    assert {(p["a"], p["b"]) for p in g["pairs"]} == {(p["a"], p["b"]) for p in L.build(corpus(8))["pairs"]}, g["pairs"]
    assert len(g["pairs"]) == 8


def test_unread_references_are_listed():
    """読めない書き方の参照は、組にはならなくても一覧に出る。"""
    for tail in ("の第 2 項による", "の (2) による", "§2 による", "の項番 2 による", "の\n2 による", "の 2 号による"):
        g = L.build(corpus(6, tail=tail))
        assert len(g["pairs"]) == 6 or len(g["unresolved"]) == 6, (tail, len(g["pairs"]), len(g["unresolved"]))
        assert g["document_only"] == 0, (tail, g["document_only"])
    C = corpus(6)
    C[0]["text"] = C[0]["text"].replace("AB-102 の 2 による", "「AB-102 の 2 による」")
    g = L.build(C)
    assert len(g["pairs"]) == 5 and [(u["source"], u["target"], u["locator"]) for u in g["unresolved"]] == [(0, "AB-102", "2")]
    assert "かぎ括弧内の参照" in g["unresolved"][0]["reason"]
    assert not L.build(corpus(6))["unresolved"] and L.build(corpus(6, tail="による"))["document_only"] == 6


def test_holdout_stays_in_catalogue():
    """取り置いた「AB-101-2」への参照を、番号の似た「AB-101」への参照と読まない。"""
    C = corpus(3)
    for k in (1, 2, 3):
        C.append({"doc": "AB-101-2", "title": "AB-101-2", "section": f"AB-101-2 > 枝 > {k}. 節", "text": f"[AB-101-2 > 枝 > {k}. 節]\n{k}. 節\n\n本文。"})
    C[4]["text"] += "記録は AB-101-2 の 3 による。"
    g = L.build(C, {"AB-101-2"})
    assert (2, 4) not in {tuple(sorted((p["a"], p["b"]))) for p in g["pairs"]}, g["pairs"]               # AB-101 の 3 には結ばない
    assert any(u["source"] == 6 and u["reason"] for u in g["unresolved"]), g["unresolved"]               # どちらか決められない参照は一覧に出る
    assert "AB-101-2" not in {C[i]["doc"] for p in g["pairs"] for i in (p["a"], p["b"])} and len(g["idx"]) == 9


def test_holdout_unresolved_and_direction():
    C = corpus(6)
    g = L.build(C, {"AB-102"})
    assert all("AB-102" not in (C[p["a"]]["doc"], C[p["b"]]["doc"]) for p in g["pairs"]) and len(g["pairs"]) == 4
    C[0]["text"] += "手続は AB-103 の 9 による。"                        # 9 節は無い
    C[4]["text"] += "AB-101 の 1 を参照する。"                           # 双方向の参照は 1 組にまとめる
    g = L.build(C)
    assert len(g["pairs"]) == 6, len(g["pairs"])
    assert [(u["source"], u["target"]) for u in g["unresolved"]] == [(0, "AB-103")] and g["unresolved"][0]["reason"], g["unresolved"]
    assert "AB-103 の 9 による" in g["unresolved"][0]["quote"]
    assert all(p["quote"] in C[p["a"]]["text"] for p in g["pairs"]), "引用が元の本文と違う"   # 読み替えの「項」を残さない


def test_input_errors():
    with Space() as s:
        for rows, msg in (([{"doc": "A"}], "text"), ([{"text": "x"}], "doc"), ([{"text": "x", "doc": "A"}], "1 つしかない")):
            s.put(rows)
            code, st = s.go("links")
            assert code == 1 and st["phase"] == "failed" and msg in st["error"], st
        s.src.write_text('{"text": "x", "doc": "A"}\n{壊れた行\n', encoding="utf-8")
        assert "2 行目" in s.go("links")[1]["error"]
        assert not (s.run / "links.json").exists()


# ---------------------------------------------------------------- 一括実行
def test_all_with_fake_endpoint():
    with Space() as s, Fake() as f:
        code, st = s.go("all", f.url, name="sog-t", concurrency=3)
        assert code == 0 and st["phase"] == "done", st
        rows = [json.loads(l) for l in open(s.data / "CPT/sog-t.jsonl", encoding="utf-8")]
        links = P.read_json(s.run / "links.json")
        assert len(rows) == links["pairs"] == 12 and len({r["key"] for r in rows}) == 12
        assert all(r["text"] and r["kind"] == "sog_cot" and len(r["docs"]) == 2 for r in rows)
        assert f.peak <= 3, f.peak
        rec = P.read_json(s.data / "CPT/sog-t.sog.json")
        assert rec["input"]["sha256"] == L.sha256(s.src) and rec["output"]["sha256"] == L.sha256(s.data / "CPT/sog-t.jsonl")
        assert rec["generation"]["model"] == "fake" and rec["result"]["complete"] and rec["rules"]["rule_version"] == "2"
        assert sorted(p.name for p in (s.data / "CPT").iterdir()) == ["sog-t.jsonl", "sog-t.sog.json"]
        code, st = s.go("export", model="fake", name="sog-t")             # 上書きしない
        assert code == 1 and "既に存在する" in st["error"]
        for bad in ("../x", "a/b", ".x", "x.jsonl", "名前"):
            code, st = s.go("export", model="fake", name=bad)
            assert code == 1 and st["error"] == "データセット名には半角英数字と . _ - のみを使用し、80 文字以内で指定する。拡張子は含めない。", (bad, st)
        assert s.go("export", model="fake", name="sog-u")[0] == 0


def test_holdout_through_pipeline():
    with Space() as s, Fake() as f:
        h = s.src.with_name("holdout.txt")
        h.write_text("\ufeffAB-102\nAB-105\nAB-999\n", encoding="utf-8")                    # BOM 付き、入力に無い文書も 1 つ
        assert s.go("all", f.url, name="sog-h", holdout=h)[0] == 0
        rows = [json.loads(l) for l in open(s.data / "CPT/sog-h.jsonl", encoding="utf-8")]
        assert len(rows) == 8 and not {"AB-102", "AB-105"} & {d for r in rows for d in r["docs"]}
        links = P.read_json(s.run / "links.json")
        assert links["held_docs"] == 2 and links["held_unknown"] == ["AB-999"] and links["to_held"] == 2
        h.write_text("AB-102\nAB-105\nAB-107\n", encoding="utf-8")                           # 作成の後で一覧を変える
        for action in ("generate", "export"):
            code, st = s.go(action, f.url if action == "generate" else None, **({} if action == "generate" else {"gen": s.gen().name, "name": "sog-i"}))
            assert code == 1 and "更新されている" in st["error"], st
        s.run = s.run.with_name("r2")
        for text in ("AB-102.md\n", "ＡＢ－１０２\n", "# 注記だけ\n", ""):                       # 1 つも合わない一覧では始めない
            h.write_text(text, encoding="utf-8")
            code, st = s.go("links", holdout=h)
            assert code == 1 and "一致するものがない" in st["error"], st


def test_holdout_ids_with_spaces_and_commas():
    """空白を含む文書 ID も、除外一覧の行全体で 1 文書として外す (コーパスの文書 ID を渡して読む)。「,」で区切った行は 2 文書として外す。
    生成と出力の前の確かめも、同じ読み方で照らす。"""
    with Space() as s, Fake() as f:
        C = corpus()
        for c in C:
            if c["doc"] == "AB-104":
                c["doc"] = "AB-104 規程"                                      # 文書 ID に空白を含む (title は AB-104 のまま)
        s.put(C)
        h = s.src.with_name("holdout.txt")
        h.write_text("AB-104 規程\nAB-105\n", encoding="utf-8")
        assert s.go("links", holdout=h)[0] == 0
        links, sel = P.read_json(s.run / "links.json"), P.read_lines(s.run / "graph" / P.SELECTED)
        assert links["held_docs"] == 2 and links["held_unknown"] == [] and links["pairs"] == 9, links          # 隣どうしの 2 文書で 3 組が外れる
        assert not {"AB-104 規程", "AB-105"} & {C[i]["doc"] for p in sel for i in p["chunks"]}, sel
        assert s.go("trial", f.url, n=1)[0] == 0
        # 選定に除外文書のチャンクが入っていれば (旧版の抽出や書き換え)、生成も出力もしない
        i = next(k for k, c in enumerate(C) if c["doc"] == "AB-104 規程")
        sel[-1].update(chunks=[sel[-1]["chunks"][0], i], docs=[sel[-1]["docs"][0], "AB-104 規程"])
        write_rows(s.run / "graph" / P.SELECTED, sel)
        calls = sum(f.calls.values())
        for action, url, kw in (("generate", f.url, {}), ("export", None, dict(gen=s.gen().name, name="bad"))):
            code, st = s.go(action, url, **kw)
            assert code == 1 and "除外文書が含まれている" in st["error"], (action, st)
        assert sum(f.calls.values()) == calls and not (s.data / "CPT").exists()
        # 「,」で区切った 1 行は、2 文書として外す
        s.run = s.run.with_name("r2")
        h.write_text("AB-102,AB-105\n", encoding="utf-8")
        assert s.go("links", holdout=h)[0] == 0
        links, sel = P.read_json(s.run / "links.json"), P.read_lines(s.run / "graph" / P.SELECTED)
        assert links["held_docs"] == 2 and links["held_unknown"] == [] and links["pairs"] == 8, links
        assert not {"AB-102", "AB-105"} & {d for p in sel for d in p["docs"]}, sel


def test_holdout_filename_collision():
    with Space() as s:
        C = corpus(4)
        for c in C:
            if c["doc"] in ("AB-101", "AB-103"):
                c["doc"] = "試験A/試験B" if c["doc"] == "AB-101" else "試験A／試験B"
                c.pop("title")
        s.put(C)
        h = s.src.with_name("holdout.txt")
        h.write_text("試験A/試験B\n", encoding="utf-8")
        code, state = s.go("links", holdout=h)
        assert code == 1 and "同名" in state["error"] and not (s.run / "links.json").exists()


def test_context_stays_in_document():
    import sog_agent_jobs as J
    C = corpus(3)
    C[0].update(part=1, section="1. 範囲")
    C.insert(0, dict(doc="AB-100", section="1. 範囲", text="直前の文書の末尾", part=0))
    p = dict(type="cot", link="ref", chunks=[1, 5])
    for fn in (J.build_prompt, J.source_text):
        assert C[0]["text"] not in fn(C, p)
    C[0]["doc"] = C[1]["doc"]
    for fn in (J.build_prompt, J.source_text):
        assert C[0]["text"] in fn(C, p)


def test_legacy_holdout_and_context():
    with Space() as s, Fake() as f:
        C = corpus(4)
        C[0].update(part=1, section="1. 範囲")
        C.insert(0, dict(doc="AB-100", section="1. 範囲", text="評価用の文書", part=0))
        s.put(C)
        h = s.src.with_name("holdout.txt")
        h.write_text("AB-100\n", encoding="utf-8")
        assert s.go("all", f.url, name="good", holdout=h)[0] == 0
        g = s.gen()
        settings = P.read_json(g / "settings.json")
        settings.pop("context_scope")
        P.write_json(g / "settings.json", settings)
        code, state = s.go("export", name="old", gen=g.name)
        assert code == 1 and "別文書" in state["error"]
        # 旧版の選定に評価用の文書が残っていれば、生成と出力の両方を拒否する。
        selected = s.run / "graph" / P.SELECTED
        pairs = P.read_lines(selected)
        pairs[0]["chunks"][0] = 0
        selected.write_text("".join(json.dumps(p) + "\n" for p in pairs))
        calls = f.calls.copy()
        for action, url, kw in (("generate", f.url, {}), ("export", None, dict(name="old", gen=g.name))):
            code, state = s.go(action, url, **kw)
            assert code == 1 and "除外文書" in state["error"]
        assert f.calls == calls and not (s.data / "CPT/old.jsonl").exists()


def test_small_input_finishes():
    """対象が 2〜5 チャンクでも、組の選択が終わる。"""
    for n in (2, 3, 4, 5):
        with Space() as s:
            c = corpus(2)
            C = [c[0], c[4], c[1], c[3]][:n]                                  # 参照元と参照先を先に置く
            while len(C) < n:
                C.append({**C[0], "section": C[0]["section"] + "の続き", "text": "本文の続き。"})
            s.put(C)
            assert s.go("links")[0] == 0 and P.read_json(s.run / "links.json")["pairs"] >= 1, n


def test_all_checks_name_first():
    with Space() as s, Fake() as f:
        (s.data / "CPT").mkdir(parents=True); (s.data / "CPT/sog-t.jsonl").write_text("")
        for name in ("sog-t", "規程_1"):
            assert s.go("all", f.url, name=name)[0] == 1
        assert not f.calls


def test_changed_prompt_goes_to_another_folder():
    with Space() as s, Fake() as f:
        old, script = P.TEXT_SCRIPTS, s.src.with_name("prompt.txt")
        try:
            script.write_text("版 1"); P.TEXT_SCRIPTS = (str(script),)
            s.go("links"); s.go("trial", f.url, n=3)
            first = s.gen().name
            script.write_text("版 2")
            assert s.go("generate", f.url)[0] == 0
            gens = {g.name: P.read_json(g / "settings.json")["scripts"]["prompt.txt"] for g in (s.run / "gen").iterdir()}
            assert len(gens) == 2 and len(set(gens.values())) == 2
            second = next(g for g in gens if g != first)
            assert s.go("export", gen=second, name="sog-v")[0] == 0
            rec = P.read_json(s.data / "CPT/sog-v.sog.json")
            assert rec["output"]["rows"] == 12 and rec["generation"]["scripts"]["prompt.txt"] == gens[second]
        finally:
            P.TEXT_SCRIPTS = old


def test_permanent_failures_do_not_look_done():
    """いつも失敗する組があるときは完了にせず、all は欠けたまま出力しない。書けた本数は画面の値と合う。"""
    for k in (1, 4):
        bad = {f"AB-{101 + i}" for i in range(k)}
        with Space() as s, Fake(lambda d, n: "500" if d[0] in bad else "ok") as f:
            code, st = s.go("all", f.url, name="sog-p")
            assert code == 1 and st["counts"] == {"total": 12, "ok": 12 - k, "ng": 0, "failed": k} and f"{k} 件は" in st["error"], st
            assert "エンドポイントは応答している" in st["error"] and not (s.data / "CPT/sog-p.jsonl").exists()
            assert P.read_json(s.gen() / "summary.json")["accepted"] == 12 - k == len(s.keys())
            before = sum(f.calls.values())
            assert s.go("generate", f.url)[0] == 1 and sum(f.calls.values()) - before == 3 * k      # 2 回目は残りの組だけを書く
            assert s.go("export", gen=s.gen().name, name="sog-p")[0] == 0                          # 書けた分の出力は、明示すればできる
            assert not P.read_json(s.data / "CPT/sog-p.sog.json")["result"]["complete"]


def test_stop_and_resume():
    with Space() as s, Fake(delay=0.15) as f:
        assert s.go("links")[0] == 0
        cmd = [sys.executable, str(HERE / "sog_pipeline.py"), "generate", "--run", str(s.run), "--endpoint", f.url, "--model", "fake", "--concurrency", "2"]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        end = time.time() + 60
        while time.time() < end and (P.read_json(s.run / "state.json").get("counts") or {}).get("ok", 0) < 3:
            time.sleep(0.05)
        t = time.time(); p.send_signal(signal.SIGTERM); code = p.wait(30)
        st = P.read_json(s.run / "state.json")
        assert code == 130 and st["phase"] == "stopped" and time.time() - t < 10, (code, st)
        n = len(s.keys())
        assert 3 <= n < 12, n
        with open(s.gen() / "texts.jsonl", "a", encoding="utf-8") as fh:   # 強制終了で書きかけになった行
            fh.write('{"key": "h1_ref-0000')
        assert s.go("generate", f.url)[0] == 0
        keys = s.keys()
        assert len(keys) == len(set(keys)) == 12, (len(keys), len(set(keys)))
        calls = sum(f.calls.values())
        assert s.go("generate", f.url)[0] == 0 and sum(f.calls.values()) == calls   # 済んでいれば何も要求しない


def test_stop_while_linking():
    """参照リンクの計算中でも、区切りを待たずに止まる。"""
    with Space() as s:
        s.put(corpus(3000, "AB-{:05d}"))
        p = subprocess.Popen([sys.executable, str(HERE / "sog_pipeline.py"), "links", "--run", str(s.run), "--src", str(s.src)], stdout=subprocess.DEVNULL)
        end = time.time() + 60
        while time.time() < end and P.read_json(s.run / "state.json").get("step") != "参照関係の抽出":
            time.sleep(0.02)
        time.sleep(0.3); t = time.time(); p.send_signal(signal.SIGTERM); code = p.wait(60)
        st = P.read_json(s.run / "state.json")
        assert code == 130 and st["phase"] == "stopped" and st["step"] == "参照関係の抽出" and time.time() - t < 3, (code, st, time.time() - t)
        assert not (s.run / "links.json").exists()


def test_rejects_are_retried_once():
    def behave(docs, n):
        return "bad" if docs[0] == "AB-101" or (docs[0] == "AB-102" and n == 1) else "length" if docs[0] == "AB-103" and n == 1 else "ok"
    with Space() as s, Fake(behave) as f:
        s.go("links")
        code, st = s.go("generate", f.url)
        assert code == 0 and st["counts"] == {"total": 12, "ok": 11, "ng": 1, "failed": 0}, st
        tot = P.read_json(s.gen() / "summary.json")
        assert (tot["accepted"], tot["rejected"], tot["untried"], tot["given_up"], tot["remaining"], tot["rejected_texts"]) == (11, 1, 0, 1, 0, 4), tot
        assert tot["reasons"]["断片の文書に触れていない"] == 3 and tot["tokens"] > 0
        s.go("generate", f.url)
        assert f.calls[("AB-101", "AB-102")] == 2                         # 3 回目は書かない


def test_trial_then_generate():
    with Space() as s, Fake(lambda d, n: "bad" if n == 1 and d[0] < "AB-104" else "ok") as f:
        s.go("links")
        code, st = s.go("trial", f.url, n=5)
        t1 = P.read_json(s.gen() / "trial.json")
        assert code == 0 and st["counts"]["total"] == 5 == len(t1["keys"]) and max(f.calls.values()) == 1   # 試し書きは書き直さない
        tot = P.read_json(s.gen() / "summary.json")
        assert tot["accepted"] + tot["rejected"] == 5 and tot["untried"] == 7 and tot["remaining"] == 12 - tot["accepted"], tot
        s.go("trial", f.url, n=5)
        assert not set(t1["keys"]) & set(P.read_json(s.gen() / "trial.json")["keys"])                       # 2 回目は別の組
        assert s.go("generate", f.url)[0] == 0
        assert len(s.keys()) == len(set(s.keys())) == 12


def test_endpoint_failures():
    with Space() as s:
        s.go("links")
        code, st = s.go("generate", "http://127.0.0.1:9/v1")
        assert code == 1 and "応答しない" in st["error"] and not (s.run / "gen").exists(), st
        down = [False]
        with Fake(lambda d, n: "500" if down[0] else "ok") as f:
            code, st = s.go("trial", f.url, n=4)
            assert code == 0
            down[0] = True
            code, st = s.go("generate", f.url)
            assert code == 1 and "失敗したため停止" in st["error"] and "500" in st["error"] and sum(f.calls.values()) <= 4 + P.MAX_ERRORS + 4, st
            assert P.read_json(s.gen() / "summary.json")["accepted"] == 4
            down[0] = False
            assert s.go("generate", f.url)[0] == 0 and len(set(s.keys())) == 12
            args = ["generate", "--run", str(s.run), "--endpoint", f.url, "--model", "other"]
            assert P.main(args) == 1 and "other" in P.read_json(s.run / "state.json")["error"]


def test_endpoint_and_request_settings():
    with Space() as s, Fake() as a, Fake() as b:
        assert s.go("links")[0] == 0
        for key in ("model", "temperature", "messages", "max_tokens", "max_completion_tokens", "n", "stream", "stop", "response_format"):
            code, st = s.go("trial", a.url, extra_body=json.dumps({key: "other"}))
            assert code == 1 and f"指定できない項目 {key} がある" in st["error"] and not a.calls, st
        for raw in ("[1]", "{"):
            code, st = s.go("trial", a.url, extra_body=raw)
            assert code == 1 and "JSON のオブジェクト" in st["error"] and not a.calls, st
        assert s.go("trial", a.url, n=3)[0] == 0
        settings = s.gen() / "settings.json"
        before = settings.read_bytes()
        code, st = s.go("generate", b.url)
        assert code == 1 and "LLM エンドポイントが異なる" in st["error"] and a.url in st["error"] and "接続先" not in st["error"] and not b.calls, st
        assert settings.read_bytes() == before and len(s.keys()) == 3
        assert s.go("generate", a.url + "/")[0] == 0 and len(s.keys()) == 12
        assert sum(a.calls.values()) == 12


def test_endpoint_host_is_checked_first():
    """LLM エンドポイントの接続先は、問い合わせる前に確かめる。既定で許可するのはこの機体 (localhost・127.0.0.1・::1) だけで、
    環境変数 SOG_ALLOWED_HOSTS に並べた接続先を足せる (学習コンソールの sog_jobs.endpoint_problem と同じ規則と文)。"""
    want = ("LLM エンドポイントの接続先 127.0.0.2 は許可されていない。この機体の LLM(localhost)を指定するか、"
            "学習コンソールの環境変数 SOG_ALLOWED_HOSTS に接続先を追加する。")
    with Space() as s, Fake(host="127.0.0.2") as f:
        assert s.go("links")[0] == 0
        for action, kw in (("trial", {"n": 1}), ("generate", {})):
            code, st = s.go(action, f.url, **kw)
            assert code == 1 and st["error"] == want, (action, st)
        assert f.gets == 0 and not f.calls and not (s.run / "gen").exists()   # 許可していない接続先には問い合わせない
        with env(SOG_ALLOWED_HOSTS="example.org, [127.0.0.2]"):
            assert s.go("trial", f.url, n=1)[0] == 0 and f.gets >= 1 and sum(f.calls.values()) == 1
    with env(SOG_ALLOWED_HOSTS=" Example.ORG,,[2001:db8::1]\tother "):
        assert P.allowed_hosts() == {"localhost", "127.0.0.1", "::1", "example.org", "2001:db8::1", "other"}
        assert P.endpoint_problem("http://EXAMPLE.org:8000/v1") is None and P.endpoint_problem("http://[2001:db8::1]:8000/v1") is None
    for url in ("http://localhost:8000/v1", "http://LOCALHOST/v1", "http://127.0.0.1:9/v1", "https://[::1]:8000/v1"):
        assert P.endpoint_problem(url) is None, url
    assert P.endpoint_problem("http://example.org/v1").startswith("LLM エンドポイントの接続先 example.org は許可されていない。")
    for url in ("file://localhost/v1", "localhost:8000/v1", ""):
        assert P.endpoint_problem(url) == "LLM エンドポイントには、http:// または https:// で始まる URL を指定する。", url


def test_selection_integrity():
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        path = s.run / "graph" / P.SELECTED
        lines = path.read_bytes().splitlines(keepends=True)
        selected = next(line for line in lines if P.key_of(json.loads(line)) in s.keys())
        invalid = json.loads(lines[0])
        invalid["chunks"][0] = -1
        cases = (selected, lines[0] + b"".join(lines[:-1]), b"".join(lines[::-1]),
                 json.dumps(invalid).encode() + b"\n" + b"".join(lines[1:]), b"".join(lines)[:-3])
        for data in cases:
            path.write_bytes(data)
            for action, url, kw in (("generate", f.url, {}), ("export", None, dict(name="bad", gen=s.gen().name))):
                code, st = s.go(action, url, **kw)
                assert code == 1 and "チャンクペア" in st["error"], st
            assert path.read_bytes() == data and sum(f.calls.values()) == 1
            assert not (s.data / "CPT").exists()
        # 旧版のファイルでも欠損を検出し、元通りなら再出力できる。
        links = P.read_json(s.run / "links.json")
        links.pop("selected_sha256")
        P.write_json(s.run / "links.json", links)
        path.write_bytes(selected)
        assert s.go("export", name="bad", gen=s.gen().name)[0] == 1
        path.write_bytes(b"".join(lines))
        assert s.go("export", name="good", gen=s.gen().name)[0] == 0


def test_corrupt_history_is_not_exported():
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        path = s.gen() / "texts.jsonl"
        row = json.loads(path.read_bytes())
        cases = (({"model": "other"}, "モデル名または文書 ID"), ({"docs": ["other"]}, "モデル名または文書 ID"),
                 ({"src_idxs": [0, 0]}, "チャンクペアが一致しない"), ({}, "キーが重複"))
        for change, why in cases:
            broken = json.dumps({**row, **change}) + "\n"
            path.write_text(broken if change else broken * 2)
            for action, url, kw in (("export", None, dict(name="bad", gen=s.gen().name)), ("generate", f.url, {})):
                code, st = s.go(action, url, **kw)
                assert code == 1 and st["phase"] == "failed" and why in st["error"], (change, action, st)
            assert sum(f.calls.values()) == 1 and not (s.data / "CPT").exists()
        # 改行のない完全な最終行は出力時に変更せず、再開時にも二重生成しない。
        data = json.dumps(row).encode()
        path.write_bytes(data)
        assert s.go("export", name="ok", gen=s.gen().name)[0] == 0 and path.read_bytes() == data
        assert s.go("generate", f.url)[0] == 0
        assert len(set(s.keys())) == sum(f.calls.values()) == 12


def test_partial_tail_is_exported_without_change():
    """強制終了で末尾が書きかけでも、出力はファイルを変えずに書けた分を出す。途中の行が壊れていれば止める。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=3)[0] == 0
        acc, rej = s.gen() / "texts.jsonl", s.gen() / "texts.jsonl.rejected"
        with open(acc, "a", encoding="utf-8") as fh:
            fh.write('{"key": "h1_ref-0000')
        with open(rej, "a", encoding="utf-8") as fh:
            fh.write('{"key": "h1_ref-0001|cot", "reason": "短')
        before = acc.read_bytes(), rej.read_bytes()
        code, st = s.go("export", name="tail", gen=s.gen().name)
        assert code == 0 and st["phase"] == "done", st
        assert (acc.read_bytes(), rej.read_bytes()) == before                             # 出力では変えない
        assert len(open(s.data / "CPT/tail.jsonl", encoding="utf-8").readlines()) == 3
        assert P.read_json(s.gen() / "summary.json")["accepted"] == 3
        assert s.go("generate", f.url)[0] == 0                                            # 再開で末尾を直して続ける
        assert len(s.keys()) == len(set(s.keys())) == 12 and rej.read_bytes() == b""          # 書きかけだけの記録は空に戻る
        lines = acc.read_bytes().splitlines(keepends=True)
        cases = (("texts.jsonl", b"".join(lines[:2]) + b'{"key": "broken\n' + b"".join(lines[2:]), 3),
                 ("texts.jsonl.rejected", b"\n\r\n" + lines[0] + b'{"key": "broken\n\n', 4))       # 空行も 1 行と数える
        for name, data, n in cases:                                                       # 途中の行の破損は、どちらの記録でも止める
            p = s.gen() / name
            keep = p.read_bytes()
            p.write_bytes(data)
            assert P.has_history(s.gen())
            for action, url, kw in (("export", None, dict(name="mid", gen=s.gen().name)), ("generate", f.url, {})):
                code, st = s.go(action, url, **kw)
                assert code == 1 and f"gen/{s.gen().name}/{name} の {n} 行目" in st["error"] and "削除" in st["error"], (name, action, st)
            assert not (s.data / "CPT/mid.jsonl").exists() and p.read_bytes() == data
            p.write_bytes(keep)


def test_endpoint_change_without_history():
    """採否の記録が無い結果は、エンドポイントを変えて生成できる。記録があるのに settings.json が無ければ止める。"""
    with Space() as s, Fake(lambda d, n: "500") as down, Fake() as up:
        assert s.go("links")[0] == 0
        code, st = s.go("trial", down.url, n=1)
        assert code == 1 and (s.gen() / "settings.json").is_file() and not P.has_history(s.gen()), st
        code, st = s.go("trial", up.url, n=2)
        assert code == 0 and len(s.keys()) == 2 and P.read_json(s.gen() / "settings.json")["endpoint"] == up.url, st
        (s.gen() / "settings.json").unlink()
        for action, url, kw in (("generate", up.url, {}), ("export", None, dict(name="nosettings", gen=s.gen().name))):
            code, st = s.go(action, url, **kw)
            assert code == 1 and "settings.json)がない" in st["error"] and "「新規作成」" in st["error"], (action, st)
        assert not (s.data / "CPT/nosettings.jsonl").exists()


def test_half_line_only_is_not_history():
    """書きかけの行だけの記録は、採否の記録として数えない (LLM エンドポイントを変えてよい)。"""
    with Space() as s, Fake() as a, Fake() as b:
        assert s.go("links")[0] == s.go("trial", a.url, n=1)[0] == 0
        acc, rej = s.gen() / "texts.jsonl", s.gen() / "texts.jsonl.rejected"
        acc.write_bytes(b'{"key": "h1_ref-0000')
        rej.unlink(missing_ok=True)
        assert not P.has_history(s.gen())
        code, st = s.go("generate", b.url)
        assert code == 0 and len(s.keys()) == len(set(s.keys())) == 12 and sum(b.calls.values()) == 12, st
        assert P.read_json(s.gen() / "settings.json")["endpoint"] == b.url


def test_missing_endpoint_record():
    """生成時の LLM エンドポイントの記録が無い結果は、再開も出力もしない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        settings = P.read_json(s.gen() / "settings.json")
        settings.pop("endpoint")
        P.write_json(s.gen() / "settings.json", settings)
        code, st = s.go("generate", f.url)
        assert code == 1 and "生成時の LLM エンドポイントの記録がない" in st["error"] and "「新規作成」" in st["error"], st
        code, st = s.go("export", name="noendpoint", gen=s.gen().name)
        assert code == 1 and "LLM エンドポイントの記録がない" in st["error"], st
        assert sum(f.calls.values()) == 1 and not (s.data / "CPT/noendpoint.jsonl").exists()


def test_rows_without_key_are_named():
    """キーの無い行は、どのファイルの行かを示して止める。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        acc, rej = s.gen() / "texts.jsonl", s.gen() / "texts.jsonl.rejected"
        good = acc.read_bytes()
        row = json.loads(good)
        keyless = json.dumps({k: v for k, v in row.items() if k != "key"}).encode() + b"\n"
        for p, data in ((acc, good + keyless), (rej, b"[1]\n")):
            keep = p.read_bytes() if p.exists() else None
            p.write_bytes(data)
            for action, url, kw in (("export", None, dict(name="nokey", gen=s.gen().name)), ("generate", f.url, {})):
                code, st = s.go(action, url, **kw)
                assert code == 1 and f"gen/{s.gen().name}/{p.name} に、キー(key)がない行がある" in st["error"], (p.name, action, st)
            if keep is None:
                p.unlink()
            else:
                p.write_bytes(keep)
        assert sum(f.calls.values()) == 1 and not (s.data / "CPT/nokey.jsonl").exists()


def test_recorded_extra_body_is_named_on_export():
    """生成結果に、いまは指定できない追加のリクエスト設定が記録されていれば、その項目を示して出力しない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        path = s.gen() / "settings.json"
        keep = P.read_json(path)
        for extra, shown in (({"n": 2, "max_tokens": 10, "seed": 1}, "(max_tokens、n)"), ([1], "追加のリクエスト設定で生成された")):
            P.write_json(path, {**keep, "extra_body": extra})
            code, st = s.go("export", name="extra", gen=s.gen().name)
            assert code == 1 and shown in st["error"] and "出力できない" in st["error"] and "思考レベル" in st["error"], (extra, st)
        assert not (s.data / "CPT/extra.jsonl").exists()
        P.write_json(path, keep)
        assert s.go("export", name="extra", gen=s.gen().name)[0] == 0


def test_guards_on_state():
    with Space() as s, Fake() as f:
        assert "先に参照関係" in s.go("generate", f.url)[1]["error"]
        s.go("links"); s.go("trial", f.url, n=2)
        assert s.go("links")[0] == 0                                         # 同じ入力なら作り直さない
        s.go("trial", f.url, n=2, extra_body="{}")                           # 設定を変えると別のフォルダ
        assert len(list((s.run / "gen").iterdir())) == 2
        s.put(corpus(8))
        assert "更新されている" in s.go("generate", f.url)[1]["error"]
        assert "今回と異なるコーパス" in s.go("links")[1]["error"]
        with open(s.run.parent / ".lock", "w") as fh:                        # 同時に 2 つ動かさない
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
            before = (s.run / "state.json").read_bytes()
            assert s.go("links")[0] == 3 and (s.run / "state.json").read_bytes() == before
            P.write_json(s.run / "state.json", {"phase": "running", "step": P.LAUNCHING, "started": 1})      # 画面が起動した直後
            code, st = s.go("links")
            assert code == 3 and st["phase"] == "failed" and "ほかのジョブが実行中" in st["error"]
            s.run = s.run.with_name("r2")
            threading.Timer(0.2, lambda: fcntl.flock(fh, fcntl.LOCK_UN)).start()                             # 一瞬だけ重なった場合は待って始める
            assert s.go("links")[0] == 0


def test_lock_records_running_job():
    """置き場の .lock は "a+" で開き、保持している間だけ実行フォルダ・プロセス・動作を JSON で書く (学習コンソールの
    sog_jobs.lock_owner が読む)。終わったら (失敗しても) 空にする。ほかのジョブが保持している間は、中身を変えない。"""
    seen = []
    with Space() as s:
        lock = s.run.parent / ".lock"

        def behave(docs, n):
            seen.append(lock.read_text(encoding="utf-8"))
            return "ok"

        with Fake(behave) as f:
            assert s.go("links")[0] == 0 and lock.read_text(encoding="utf-8") == ""
            assert s.go("trial", f.url, n=2)[0] == 0
        v = json.loads(seen[0])
        assert v["run"] == str(s.run.resolve()) and v["pid"] == os.getpid() and v["action"] == "trial", v
        assert isinstance(v["started"], float) and abs(v["started"] - time.time()) < 60, v
        assert lock.read_text(encoding="utf-8") == ""
        assert s.go("generate", "http://127.0.0.1:9/v1")[0] == 1 and lock.read_text(encoding="utf-8") == ""     # 失敗しても空にする
        other = json.dumps({"run": str(s.run.with_name("r9")), "pid": 1, "action": "generate", "started": 1.0})
        with open(lock, "a+", encoding="utf-8") as fh:                          # ほかのジョブが保持している
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0); fh.truncate(); fh.write(other); fh.flush()
            assert s.go("links")[0] == 3 and lock.read_text(encoding="utf-8") == other


def test_hold_pairs():
    """--hold-pairs RATE で、選定したチャンクペアのうち round(RATE × 件数) 件を生成せずに取り置く (評価用)。取り置く組は
    キーの順から random.Random(42) で選び、links.json の held_pairs に残す。取り置いた組は生成・件数・出力に出ない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == 0
        links = P.read_json(s.run / "links.json")
        keys = sorted(P.key_of(p) for p in P.read_lines(s.run / "graph" / P.SELECTED))
        assert links["held_pairs"] == [] and links["hold_pairs"] == 0 and len(keys) == links["pairs"] == 12   # 既定は取り置かない
        s.run = s.run.with_name("r2")
        assert s.go("all", f.url, name="sog-hp", hold_pairs=0.25)[0] == 0
        links, sel = P.read_json(s.run / "links.json"), P.read_lines(s.run / "graph" / P.SELECTED)
        held = sorted(random.Random(42).sample(keys, 3))
        assert links["held_pairs"] == held and links["hold_pairs"] == 0.25 and links["pairs"] == 9 == len(sel), links
        assert not set(held) & {P.key_of(p) for p in sel} and links["selected_sha256"] == L.sha256(s.run / "graph" / P.SELECTED)
        assert links["covered"] == len({i for p in sel for i in p["chunks"]}) and len(links["examples"]) == 9
        rows = P.read_lines(s.data / "CPT/sog-hp.jsonl")
        assert len(rows) == 9 and not set(held) & {r["key"] for r in rows} and sum(f.calls.values()) == 9
        rec = P.read_json(s.data / "CPT/sog-hp.sog.json")
        assert rec["source"]["held_pairs"] == 3 and rec["source"]["pairs"] == 9 and rec["result"]["complete"], rec
        assert P.read_json(s.gen() / "summary.json")["selected"] == 9
        assert "選定したチャンクペア 12 件のうち 3 件を取り置いた" in worker_log(s)
        assert s.go("links", hold_pairs=0.25)[0] == 0 and "再利用する" in worker_log(s)      # 同じ割合なら抽出済みの結果を使う
        for kw in (dict(hold_pairs=0.5), {}):
            code, st = s.go("links", **kw)
            assert code == 1 and "今回と異なるチャンクペアの取り置きの割合で" in st["error"], (kw, st)
        # 取り置いた組が生成の対象に戻っていれば (選定ファイルの書き換え)、生成も出力もしない
        links["held_pairs"] = [P.key_of(sel[0])]
        P.write_json(s.run / "links.json", links)
        for action, url, kw in (("generate", f.url, {}), ("export", None, dict(gen=s.gen().name, name="bad"))):
            code, st = s.go(action, url, **kw)
            assert code == 1 and "取り置いたチャンクペア" in st["error"], (action, st)
        for bad in (0.6, -0.1, "nan"):
            s.run = s.run.with_name("r3")
            code, st = s.go("links", hold_pairs=bad)
            assert code == 1 and "0 以上 0.5 以下" in st["error"] and not (s.run / "links.json").exists(), (bad, st)
    for n, rate, k in ((1, 0.5, 0), (2, 0.5, 1), (3, 0.5, 2), (12, 0.1, 1)):               # 件数は round (偶数への丸め)
        with tempfile.TemporaryDirectory() as d:
            rows = [{"pid": f"h1_ref-{i:06d}", "type": "cot", "chunks": [i, i + 1]} for i in range(n)]
            write_rows(Path(d) / P.SELECTED, rows)
            assert len(P.hold_pairs(Path(d), rate)) == k == n - len(P.read_lines(Path(d) / P.SELECTED)), (n, rate)


def test_no_references():
    with Space() as s, Fake() as f:
        C = [{**c, "text": re.sub(r"本規程の許容値は、.*", "許容値は別に定める。", c["text"])} for c in corpus(3)]
        s.put(C)
        assert s.go("links")[0] == 0 and P.read_json(s.run / "links.json")["pairs"] == 0
        assert "チャンクペアがない" in s.go("generate", f.url)[1]["error"]


# ---------------------------------------------------------------- 評価用のチャンクの除外
def test_eval_chunks_are_excluded():
    """評価用のチャンクと本文が重なるチャンクは、参照元にも参照先にも使わない。記録に残し、生成と出力の前にも確かめる。"""
    with Space() as s, Fake() as f:
        C = with_bodies(corpus())
        s.put(C)
        ev = write_rows(s.src.with_name("eval.jsonl"), [{"text": C[10]["text"]}, {"text": C[18]["text"]}])   # AB-104 の 2 節 (参照先) と AB-107 の 1 節 (参照元)
        code, st = s.go("all", f.url, name="sog-e", eval_chunks=ev)
        assert code == 0, st
        links = P.read_json(s.run / "links.json")
        assert (links["pairs"], links["held_chunks"], links["chunks"]) == (10, 2, 34), links
        assert links["input"]["eval_chunks"] == str(ev.resolve()) and links["input"]["eval_chunks_sha256"] == L.sha256(ev)
        rows = [json.loads(l) for l in open(s.data / "CPT/sog-e.jsonl", encoding="utf-8")]
        assert len(rows) == 10 and not {10, 18} & {i for r in rows for i in r["src_idxs"]}
        assert all(r["sections"] == [C[i]["section"] for i in r["src_idxs"]] for r in rows)     # 組を (文書, 節) で照らせる
        rec = P.read_json(s.data / "CPT/sog-e.sog.json")
        assert rec["input"]["eval_chunks_sha256"] == L.sha256(ev) and rec["source"]["held_chunks"] == 2, rec["source"]
        assert rec["input"]["eval_chunks"] == str(ev.resolve()) and rec["input"]["eval_chunks_source"] == "given", rec["input"]
        assert links["input"]["eval_chunks_source"] == "given" and links["held_context_pairs"] == 0 == rec["source"]["held_context_pairs"]
        log = worker_log(s)
        assert "本文が重なるチャンク 2 件(うち除外文書のもの 0 件)を、参照元と参照先から除外した" in log, log
        assert "重なりのある評価用のチャンクは 2 件である" in log and "直前の文脈に" not in log, log
        # 抽出の後で一覧を変える・消すと、生成も出力もしない
        calls = sum(f.calls.values())
        with open(ev, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": C[0]["text"]}, ensure_ascii=False) + "\n")
        for why in ("更新されている", "見つからない"):
            for action, url, kw in (("generate", f.url, {}), ("export", None, dict(gen=s.gen().name, name="sog-f"))):
                code, st = s.go(action, url, **kw)
                assert code == 1 and why in st["error"] and "eval.jsonl" in st["error"], (why, action, st)
            ev.unlink(missing_ok=True)
        assert sum(f.calls.values()) == calls and not (s.data / "CPT/sog-f.jsonl").exists()
        # 除外文書の一覧と一緒に使う (除外文書のチャンクと重なるものも数える)
        h = write_rows(s.src.with_name("eval.jsonl"), [{"text": C[10]["text"]}, {"text": C[18]["text"]}])
        s.src.with_name("holdout.txt").write_text("AB-104\n", encoding="utf-8")
        s.run = s.run.with_name("r2")
        assert s.go("links", holdout=s.src.with_name("holdout.txt"), eval_chunks=h)[0] == 0
        links = P.read_json(s.run / "links.json")
        assert (links["pairs"], links["held_chunks"], links["chunks"], links["held_docs"]) == (9, 2, 32, 1), links
        assert "(うち除外文書のもの 1 件)" in worker_log(s)


def test_eval_chunks_without_overlap_and_no_list():
    """重なるチャンクが無いとき・一覧を指定しないときは、その旨を worker.log に残す。"""
    with Space() as s:
        s.put(with_bodies(corpus()))
        ev = write_rows(s.src.with_name("eval.jsonl"), [{"text": "このコーパスには無い評価用の本文である。" * 3}])
        assert s.go("links", eval_chunks=ev)[0] == 0
        assert P.read_json(s.run / "links.json")["held_chunks"] == 0 and P.read_json(s.run / "links.json")["pairs"] == 12
        assert "重なるチャンクはなかった" in worker_log(s)
        s.run = s.run.with_name("r2")
        assert s.go("links")[0] == 0 and "本文の重なりによる除外は行わない" in worker_log(s)
        links = P.read_json(s.run / "links.json")
        assert links["input"]["eval_chunks"] is None and links["input"]["eval_chunks_sha256"] is None and links["held_chunks"] == 0
        assert links["input"]["eval_chunks_source"] == "default_missing", links["input"]


def test_eval_chunks_input_errors():
    """評価用のチャンクの一覧を読めない・照合に使えないときは、外さないまま進めずに止める。"""
    with Space() as s:
        s.put(with_bodies(corpus()))
        ev = s.src.with_name("eval.jsonl")
        cases = ((None, "読み込めない"), ('{"text": "' + "あいうえお" * 6 + '"}\n{壊れた行\n', "2 行目"),
                 ('{"id": 1}\n', "本文 (text) がない"), ('{"text": "短い本文。"}\n', "短く"))
        for data, why in cases:
            if data is None:
                ev.unlink(missing_ok=True)
            else:
                ev.write_text(data, encoding="utf-8")
            code, st = s.go("links", eval_chunks=ev)
            assert code == 1 and st["phase"] == "failed" and why in st["error"] and "評価用のチャンク" in st["error"], (data, st)
            assert not (s.run / "links.json").exists()


def test_selection_with_eval_chunk_is_refused():
    """選定ファイルに評価用のチャンクが入っていれば (旧版の抽出や書き換え)、生成も出力もしない。"""
    with Space() as s, Fake() as f:
        C = with_bodies(corpus())
        s.put(C)
        ev = write_rows(s.src.with_name("eval.jsonl"), [{"text": C[10]["text"]}])
        assert s.go("links", eval_chunks=ev)[0] == s.go("trial", f.url, n=1)[0] == 0
        path = s.run / "graph" / P.SELECTED
        pairs = P.read_lines(path)
        pairs[0].update(chunks=[6, 10], docs=[C[6]["doc"], C[10]["doc"]])
        write_rows(path, pairs)
        calls = sum(f.calls.values())
        for action, url, kw in (("generate", f.url, {}), ("export", None, dict(gen=s.gen().name, name="bad"))):
            code, st = s.go(action, url, **kw)
            assert code == 1 and "評価用のチャンクと本文が重なるチャンク" in st["error"], (action, st)
        assert sum(f.calls.values()) == calls and not (s.data / "CPT").exists()


def test_default_eval_chunks():
    """--eval-chunks を省略すると、SPA の生成と同じ既定のファイル (環境変数 CPT_HELDOUT、無ければ guards.DEFAULT_HELDOUT) で外す。
    既定のファイルが無ければ照合せずに続けて、その旨と決まり方 (eval_chunks_source) を残す。--no-eval-chunks では照合しない。"""
    with Space() as s, Fake() as f:
        C = with_bodies(corpus())
        s.put(C)
        ev = write_rows(s.src.with_name("eval.jsonl"), [{"text": C[10]["text"]}])

        def used():
            return {i for p in P.read_lines(s.run / "graph" / P.SELECTED) for i in p["chunks"]}

        with env(CPT_HELDOUT=str(ev)):
            assert s.go("all", f.url, name="sog-d")[0] == 0
            links = P.read_json(s.run / "links.json")
            assert links["input"]["eval_chunks"] == str(ev.resolve()) and links["input"]["eval_chunks_sha256"] == L.sha256(ev), links["input"]
            assert links["input"]["eval_chunks_source"] == "default" and links["held_chunks"] == 1 and 10 not in used(), links
            assert f"既定の {ev.resolve()} を使用する" in worker_log(s)
            rec = P.read_json(s.data / "CPT/sog-d.sog.json")["input"]
            assert (rec["eval_chunks"], rec["eval_chunks_sha256"], rec["eval_chunks_source"]) == (str(ev.resolve()), L.sha256(ev), "default"), rec
            assert s.go("links")[0] == 0 and "再利用する" in worker_log(s)       # 同じ既定なら、抽出済みの結果を使う
            s.run = s.run.with_name("r2")
            assert s.go("links", no_eval_chunks=True)[0] == 0                  # 照合しない指定
            links = P.read_json(s.run / "links.json")
            assert links["input"]["eval_chunks"] is None and links["input"]["eval_chunks_source"] == "none" and 10 in used(), links
            assert "使用しない指定のため、本文の重なりによる除外は行わない" in worker_log(s)
            code, st = s.go("links")                                          # 照合しないで抽出したフォルダで、既定の一覧を使うことはできない
            assert code == 1 and "今回と異なる評価用のチャンクの一覧で" in st["error"], st
        with env(CPT_HELDOUT=None), patched(G, "DEFAULT_HELDOUT", str(ev)):    # 環境変数が無ければ guards.DEFAULT_HELDOUT
            s.run = s.run.with_name("r3")
            assert s.go("links")[0] == 0 and 10 not in used()
            assert P.read_json(s.run / "links.json")["input"]["eval_chunks_source"] == "default"
        missing = s.src.with_name("none.jsonl")
        with env(CPT_HELDOUT=str(missing)):
            s.run = s.run.with_name("r4")
            assert s.go("links")[0] == 0 and 10 in used()
            links = P.read_json(s.run / "links.json")
            assert links["input"]["eval_chunks"] is None and links["input"]["eval_chunks_source"] == "default_missing", links["input"]
            assert "none.jsonl もないため、本文の重なりによる除外は行わない" in worker_log(s)
            s.run = s.run.with_name("r5")
            code, st = s.go("links", eval_chunks=missing)                     # 明示した一覧が無ければ止める
            assert code == 1 and "none.jsonl を読み込めない" in st["error"] and not (s.run / "links.json").exists(), st
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            P.parser().parse_args(["links", "--run", "r", "--src", "c", "--eval-chunks", "e", "--no-eval-chunks"])
            raise AssertionError("--eval-chunks と --no-eval-chunks を同時に受け付けた")
        except SystemExit as e:
            assert e.code == 2 and "not allowed with" in err.getvalue(), err.getvalue()


def ctx_corpus(rnd, layout):
    """AB-101 の 1 節を分け、評価用のチャンクと同じ本文の部分を参照のある部分の前に置いたコーパスと、評価用の本文。
    part: 見出しで分けたコーパス (2 つに分ける) / head: 3 つに分け、最後の部分の head (節の最初の 1 文) が評価用の本文 /
    flat: part の無いコーパス (2 つに分ける) / article: part の無いコーパスで、条の書き出しが 2 つ前の評価用の部分にある。"""
    C = corpus()
    sec = C[0]["section"]

    def uniq(n):
        return "".join(rnd.choice(KANA) for _ in range(n))

    # flat の「直前の部分」は 400 字。プロンプトには文脈の 1 行目だけが入るため、評価用の本文を 1 行で 400 字より長くする
    ev = ("第一条 この規程は、" if layout == "article" else "評価用の本文。") + uniq(450 if layout == "flat" else 300) + "。"
    ref = {**C[0], "text": f"[{sec}]\n本規程の許容値は、AB-102 の 2 による。" + uniq(30)}
    parts = [{**C[0], "text": f"[{sec}]\n1. 適用範囲\n\n{ev}"}]
    if layout in ("head", "article"):
        parts.append({**C[0], "text": f"[{sec}]\n" + uniq(80)})
    parts.append(ref)
    if layout in ("part", "head"):
        for k, c in enumerate(parts):
            c["part"] = k
            if k and layout == "head":
                c["head"] = ev[:60]
        return parts + C[1:], ev
    C = [{k: v for k, v in c.items() if k != "part"} for c in parts + C[1:]]
    return C, ev


def test_context_from_eval_chunk_is_excluded():
    """組のチャンクの「直前の文脈」(guards.context_block) の元が評価用のチャンクと重なる組は、使わない。
    part の有無の両方で、節の最初の 1 文 (head) と、規定の条の書き出し (2 つ前まで) も照らす。生成と出力の前にも確かめる。"""
    import sog_agent_jobs as J
    rnd = random.Random(3)
    for layout in ("part", "head", "flat", "article"):
        C, ev_body = ctx_corpus(rnd, layout)
        ref = 2 if layout in ("head", "article") else 1                       # 参照のある部分 (AB-101 の 1 節の最後の部分)
        regulation = {**G.REGULATION_TITLES, "AB-101": "架空の安全規則"} if layout == "article" else G.REGULATION_TITLES
        with Space() as s, Fake() as f, patched(G, "REGULATION_TITLES", regulation):
            s.put(C)
            prompt = J.build_prompt(C, {"type": "cot", "link": "ref", "chunks": [ref, ref + 4]})
            assert ev_body[:40] in prompt or ev_body[-40:] in prompt, layout                       # 外さなければ、評価用の本文が入る
            ev = write_rows(s.src.with_name("eval.jsonl"), [{"text": C[0]["text"]}])
            assert s.go("links", eval_chunks=ev)[0] == 0, layout
            links, sel = P.read_json(s.run / "links.json"), P.read_lines(s.run / "graph" / P.SELECTED)
            assert links["held_chunks"] == 1 and links["held_context_pairs"] == 1 and links["pairs"] == 11, (layout, links)
            assert not any({0, ref} & set(p["chunks"]) for p in sel), (layout, sel)
            assert all(ev_body[:40] not in J.build_prompt(C, p) and ev_body[-40:] not in J.build_prompt(C, p) for p in sel), layout
            assert "直前の文脈に、評価用のチャンクと重なるチャンクの本文が入るチャンクペア 1 件も除外した" in worker_log(s), layout
            assert s.go("trial", f.url, n=1)[0] == 0
            # 旧版の抽出のように、選定に残っていれば、生成も出力もしない
            sel[-1].update(chunks=[ref, ref + 4], docs=[C[ref]["doc"], C[ref + 4]["doc"]])
            write_rows(s.run / "graph" / P.SELECTED, sel)
            calls = sum(f.calls.values())
            for action, url, kw in (("generate", f.url, {}), ("export", None, dict(gen=s.gen().name, name="bad"))):
                code, st = s.go(action, url, **kw)
                assert code == 1 and st["error"].startswith("チャンクペアの直前の文脈に、評価用のチャンクと本文が重なる"), (layout, action, st)
            assert sum(f.calls.values()) == calls and not (s.data / "CPT").exists()
    # 規定でなければ、条の書き出しは渡さない (2 つ前の部分は文脈の元にならない)
    C, _ = ctx_corpus(rnd, "article")
    assert P.context_sources(C, 2) == {1} and P.context_sources(C, 1) == {0} and P.context_sources(C, 0) == set()
    with patched(G, "REGULATION_TITLES", {**G.REGULATION_TITLES, "AB-101": "架空の安全規則"}):
        assert P.context_sources(C, 2) == {0, 1}
    C, _ = ctx_corpus(rnd, "head")
    assert P.context_sources(C, 2) == {0, 1} and P.context_sources(C, 1) == {0} and P.context_sources(C, 0) == set()
    C[5].update(section=C[4]["section"], part=1, head="節の最初の文。")         # 別の文書の同じ名前の節は、文脈の元にならない
    assert C[5]["doc"] != C[4]["doc"] and P.context_sources(C, 5) == set()


def test_old_links_without_eval_fields():
    """評価用のチャンクの項目が無い旧版の links.json でも、再利用・生成・出力ができる。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == 0
        links = P.read_json(s.run / "links.json")
        for k in ("eval_chunks", "eval_chunks_sha256", "eval_chunks_source"):
            links["input"].pop(k)
        for k in ("held_chunks", "code"):
            links.pop(k)
        P.write_json(s.run / "links.json", links)
        assert s.go("links")[0] == 0 and "再利用する" in worker_log(s)
        assert s.go("generate", f.url)[0] == 0 and len(s.keys()) == 12
        assert s.go("export", gen=s.gen().name, name="old")[0] == 0
        rec = P.read_json(s.data / "CPT/old.sog.json")
        assert rec["source"]["held_chunks"] is None and rec["source"]["held_pairs"] == 0, rec["source"]
        assert all(rec["input"][k] is None for k in ("eval_chunks", "eval_chunks_sha256", "eval_chunks_source")), rec["input"]   # 項目は必ず置く
        ev = write_rows(s.src.with_name("eval.jsonl"), [{"text": "評価用の本文である。" * 5}])
        code, st = s.go("links", eval_chunks=ev)                        # 抽出済みのフォルダで、評価用のチャンクだけを足すことはできない
        assert code == 1 and "今回と異なる評価用のチャンクの一覧で" in st["error"], st


def test_links_names_changed_input():
    """抽出済みの実行フォルダで入力を変えると、変わった入力を名指しして止める。"""
    with Space() as s:
        h1, h2 = s.src.with_name("holdout1.txt"), s.src.with_name("holdout2.txt")
        h1.write_text("AB-102\n", encoding="utf-8"); h2.write_text("AB-103\n", encoding="utf-8")
        assert s.go("links", holdout=h1)[0] == 0
        for kw, want in ((dict(holdout=h2), "今回と異なる評価用の除外文書の一覧で"), ({}, "今回と異なる評価用の除外文書の一覧で"),
                         (dict(holdout=h1, eval_chunks=write_rows(s.src.with_name("eval.jsonl"), [{"text": "x"}])), "今回と異なる評価用のチャンクの一覧で")):
            code, st = s.go("links", **kw)
            assert code == 1 and want in st["error"] and "コーパス" not in st["error"] and "新しい実行フォルダを指定する" in st["error"], (kw, st)
        s.put(corpus(8))
        code, st = s.go("links", holdout=h2)
        assert code == 1 and "今回と異なるコーパス・評価用の除外文書の一覧で" in st["error"], st


# ---------------------------------------------------------------- 応答の扱い・失敗の記録
def test_incomplete_responses_are_rejected():
    """finish_reason が stop で本文がある応答だけを検査に回す。ほかは理由を分けて不採用とし、finish_reason を残す。"""
    how = {"AB-101": "abort", "AB-102": "none", "AB-103": "think", "AB-104": "empty", "AB-105": "length"}
    want = {"abort": ("途中で終わった (abort)", "abort"), "none": ("途中で終わった (終了理由なし)", None),
            "think": ("本文なし (思考のみ)", "stop"), "empty": ("本文なし", "stop"), "length": ("途中で切れた (出力の上限)", "length")}
    with Space() as s, Fake(lambda d, n: how.get(d[0], "ok")) as f:
        assert s.go("links")[0] == 0
        code, st = s.go("trial", f.url, n=12)
        assert code == 0 and st["counts"] == {"total": 12, "ok": 7, "ng": 5, "failed": 0}, st
        pairs = {P.key_of(p): p for p in P.read_lines(s.run / "graph" / P.SELECTED)}
        rej = P.read_lines(s.gen() / "texts.jsonl.rejected")
        got = {how[pairs[r["key"]]["docs"][0]]: (r["reason"], r["finish_reason"]) for r in rej}
        assert got == want, got
        assert all(isinstance(r["completion_tokens"], int) and isinstance(r["seconds"], float) and r["src_idxs"] for r in rej), rej
        assert sorted(P.read_json(s.gen() / "summary.json")["reasons"]) == sorted(v[0] for v in want.values())
        assert max(f.calls.values()) == 1 and "応答時間の最大" in worker_log(s)
    import run_sog as RS
    for r, why in (({"finish": "stop", "text": "本文", "reasoning": False}, None),
                   ({"finish": "stop", "text": " \n", "reasoning": True}, "本文なし (思考のみ)"),
                   ({"finish": "error", "text": "本文", "reasoning": False}, "途中で終わった (error)"),
                   ({"finish": "", "text": "本文", "reasoning": False}, "途中で終わった (終了理由なし)")):
        assert RS.incomplete(r) == why, (r, RS.incomplete(r))


def test_request_failures_are_counted_across_runs():
    """リクエストが 3 回失敗した組は、実行をまたいで数えて打ち切る。ほかの組が済んだ後の全件生成で、再度生成する。"""
    with Space() as s:
        assert s.go("links")[0] == 0
        order = P.read_lines(s.run / "graph" / P.SELECTED)
        random.Random(42).shuffle(order)                                  # サンプル生成と同じ順
        bad, key, down = tuple(order[0]["docs"]), P.key_of(order[0]), [True]
        with Fake(lambda d, n: "500" if down[0] and d == bad else "ok") as f:
            code, st = s.go("trial", f.url, n=3)
            assert code == 1 and st["counts"]["failed"] == 1 and f.calls[bad] == 3, st
            assert "1 件は、リクエストが 3 回失敗したため生成を打ち切った" in st["error"] and "残りの 9 件を先に生成し" in st["error"], st
            fail = P.read_json(s.gen() / P.FAILED)
            assert fail["endpoint"] == f.url and fail["pairs"][key]["count"] == 3 and "500" in fail["pairs"][key]["error"], fail
            tot = P.read_json(s.gen() / "summary.json")
            assert (tot["accepted"], tot["failed"], tot["remaining"], tot["given_up"]) == (2, 1, 10, 0), tot
            code, st = s.go("generate", f.url)                            # 打ち切った組には要求せず、ほかの組を先に書く
            assert code == 1 and f.calls[bad] == 3 and len(s.keys()) == 11, st
            assert "原因を確認した後に全件生成を再度実行すると" in st["error"] and P.read_json(s.gen() / "summary.json")["failed"] == 1, st
            code, st = s.go("generate", f.url)                            # ほかに残りが無ければ、打ち切った組を再度生成する
            assert code == 1 and f.calls[bad] == 6 and P.read_json(s.gen() / P.FAILED)["pairs"][key]["count"] == 3, st
            assert "再度生成する" in worker_log(s)
            down[0] = False
            code, st = s.go("generate", f.url)
            assert code == 0 and len(set(s.keys())) == 12 and not (s.gen() / P.FAILED).exists(), st
            assert P.read_json(s.gen() / "summary.json")["failed"] == 0
            assert s.go("generate", f.url)[0] == 0 and f.calls[bad] == 7             # 済んでいれば何も要求しない


def test_failure_record_is_cleaned():
    """採用済みの組の失敗の記録は消す。別のエンドポイントの記録 (採否の記録が無いうちに切り替えた場合) も消す。"""
    with Space() as s, Fake() as f, Fake() as g:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        done = s.keys()[0]
        P.write_json(s.gen() / P.FAILED, {"endpoint": f.url, "pairs": {done: {"count": 3, "error": "x", "updated": 1}}})
        assert s.go("generate", f.url)[0] == 0 and len(s.keys()) == 12 and not (s.gen() / P.FAILED).exists()
        s.run = s.run.with_name("r2")
        assert s.go("links")[0] == 0
        gen = s.run / "gen" / P.slug(P.settings_of(argparse.Namespace(model="fake", extra_body='{"reasoning_effort": "low"}')))
        gen.mkdir(parents=True)
        P.write_json(gen / P.FAILED, {"endpoint": f.url, "pairs": {done: {"count": 3, "error": "x", "updated": 1}}})
        assert s.go("trial", g.url, n=2)[0] == 0 and not (gen / P.FAILED).exists() and len(s.keys()) == 2


def test_request_timeout_counts_as_failure():
    """応答しない LLM への要求は時間切れで失敗とし、3 回で打ち切る。"""
    with Space() as s, patched(P, "TIMEOUT_S", 0.3):
        assert s.go("links")[0] == 0
        bad = tuple(P.read_lines(s.run / "graph" / P.SELECTED)[0]["docs"])
        with Fake(lambda d, n: "hang" if d == bad else "ok") as f:
            code, st = s.go("generate", f.url)
            assert code == 1 and st["counts"]["failed"] == 1 and f.calls[bad] == 3 and len(s.keys()) == 11, st
            err = next(iter(P.read_json(s.gen() / P.FAILED)["pairs"].values()))
            assert err["count"] == 3 and "timed out" in err["error"], err
            assert "1 件は" in st["error"] and "応答している" in st["error"], st


def test_stop_while_waiting_for_response():
    """応答を待っている間に止めても、時間切れを待たずに止まる。止めたときの要求は失敗に数えない。"""
    with Space() as s, Fake(lambda d, n: "hang") as f:
        assert s.go("links")[0] == 0
        cmd = [sys.executable, str(HERE / "sog_pipeline.py"), "generate", "--run", str(s.run), "--endpoint", f.url, "--model", "fake", "--concurrency", "2"]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        end = time.time() + 60
        while time.time() < end and f.now < 2:
            time.sleep(0.05)
        assert f.now == 2, f.now
        t = time.time(); p.send_signal(signal.SIGTERM); code = p.wait(30)
        st = P.read_json(s.run / "state.json")
        assert code == 130 and st["phase"] == "stopped" and time.time() - t < 10, (code, st)
        assert st["counts"]["failed"] == 0 and not (s.gen() / P.FAILED).exists()


# ---------------------------------------------------------------- トークン数
def test_token_count_mode():
    """トークナイザが無いときは推定値と記録し、その旨を worker.log に残す。実測の記録は、出力のときに推定値で上書きしない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == 0
        assert P.read_json(s.run / "links.json")["token_mode"] == P.ESTIMATED
        assert "見つからないため、トークン数は推定値" in worker_log(s)
        assert s.go("trial", f.url, n=2)[0] == 0
        tot = P.read_json(s.gen() / "summary.json")
        assert tot["token_mode"] == P.ESTIMATED and tot["tokens"] > 0, tot
        with patched(P, "Tokens", Measured):
            assert s.go("generate", f.url)[0] == 0
        summary = s.gen() / "summary.json"
        tot, before = P.read_json(summary), summary.read_bytes()
        texts = [r["text"] for r in P.read_lines(s.gen() / "texts.jsonl")]
        assert tot["token_mode"] == P.MEASURED and tot["tokens"] == sum(map(len, texts)), tot
        assert s.go("export", gen=s.gen().name, name="tok")[0] == 0           # トークナイザの無い所で出力する
        assert summary.read_bytes() == before
        res = P.read_json(s.data / "CPT/tok.sog.json")["result"]
        assert res["token_mode"] == P.MEASURED and res["tokens"] == tot["tokens"] and res["ratio_to_source"] is None, res
        assert "数え方が異なる" in worker_log(s)
        legacy = {k: v for k, v in tot.items() if k not in ("token_mode", "tokens_sha256")}      # 数え方の記録が無い旧版
        P.write_json(summary, legacy)
        before = summary.read_bytes()
        assert s.go("export", gen=s.gen().name, name="tok2")[0] == 0
        assert summary.read_bytes() == before and "summary.json は更新しない" in worker_log(s)
        res = P.read_json(s.data / "CPT/tok2.sog.json")["result"]
        assert res["token_mode"] == P.ESTIMATED and res["ratio_to_source"] is not None, res


def test_tokens_fallback_and_stop():
    """トークナイザが読めなければ理由を付けて推定値にする。停止の指示 (Stopped) は握りつぶさない。"""
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "tokenizer.json"
        bad.write_text("{壊れた", encoding="utf-8")
        t = P.Tokens(bad)
        assert t.tok is None and t.mode == P.ESTIMATED and "読み込めない" in t.note and t.count(["あいう"]) == 1, t.note
        t = P.Tokens(Path(d) / "none.json")
        assert t.tok is None and "見つからない" in t.note
        old = os.environ.get("SOG_TOKENIZER")
        try:
            os.environ["SOG_TOKENIZER"] = str(bad)                       # 場所は環境変数でも指定できる
            assert "tokenizer.json を読み込めない" in P.Tokens().note
        finally:
            if old is None:
                os.environ.pop("SOG_TOKENIZER", None)
            else:
                os.environ["SOG_TOKENIZER"] = old
        assert "no-such-folder" in P.Tokens().note

        class Tok:
            @staticmethod
            def from_file(_):
                raise P.Stopped

        with fake_module("tokenizers", types.SimpleNamespace(Tokenizer=Tok)):
            try:
                P.Tokens(bad)
            except P.Stopped:
                pass
            else:
                raise AssertionError("停止の指示を握りつぶした")


def test_stop_while_counting_tokens():
    """トークナイザの読み込み中に止めると、links.json を書かずに止まる (完了にしない)。再度実行すると最初から抽出する。"""
    with tempfile.TemporaryDirectory() as d, Space() as s:
        path = Path(d) / "tokenizer.json"
        path.write_text("{}", encoding="utf-8")

        class Tok:
            @staticmethod
            def from_file(_):
                handler = signal.getsignal(signal.SIGTERM)
                assert callable(handler) and "on_signal" in getattr(handler, "__qualname__", ""), handler
                signal.raise_signal(signal.SIGTERM)                      # 読み込みの途中で、停止の指示が届く
                return types.SimpleNamespace(encode_batch=lambda texts, add_special_tokens: [types.SimpleNamespace(ids=list(t)) for t in texts])

        class Here(P.Tokens):
            def __init__(self, _=None):
                super().__init__(path)

        with patched(P, "Tokens", Here), fake_module("tokenizers", types.SimpleNamespace(Tokenizer=Tok)):
            code, st = s.go("links")
        assert code == 130 and st["phase"] == "stopped" and st["step"] == "トークン数の計算", (code, st)
        assert not (s.run / "links.json").exists() and "参照関係は抽出していない" in worker_log(s)
        assert s.go("links")[0] == 0 and (s.run / "links.json").exists()


def test_export_row_tokens():
    """出力の各行に、トークナイザがあれば n_tokens を書く。.sog.json の output に行の最大 (max_row_tokens) と数え方 (token_mode) を残す。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=3)[0] == 0
        with patched(P, "Tokens", Measured):
            assert s.go("export", gen=s.gen().name, name="tok-m")[0] == 0
        rows, out = P.read_lines(s.data / "CPT/tok-m.jsonl"), P.read_json(s.data / "CPT/tok-m.sog.json")["output"]
        assert len(rows) == 3 and all(type(r["n_tokens"]) is int and r["n_tokens"] == len(r["text"]) for r in rows), rows
        assert out["max_row_tokens"] == max(len(r["text"]) for r in rows) and out["token_mode"] == P.MEASURED, out
        assert out["sha256"] == L.sha256(s.data / "CPT/tok-m.jsonl") and out["rows"] == 3
        assert s.go("export", gen=s.gen().name, name="tok-e")[0] == 0               # トークナイザが無いときは書かない
        rows, out = P.read_lines(s.data / "CPT/tok-e.jsonl"), P.read_json(s.data / "CPT/tok-e.sog.json")["output"]
        assert not any("n_tokens" in r for r in rows) and out["max_row_tokens"] is None and out["token_mode"] == P.ESTIMATED, out
        assert [r["text"] for r in rows] == [r["text"] for r in P.read_lines(s.data / "CPT/tok-m.jsonl")]


def test_length_check_uses_tokens():
    """トークナイザがあれば、品質チェック (sog_agent_jobs.check_output) に 1 本のトークン数を数える関数 (count_tokens) を渡し、
    長さをトークン数で確かめる (一括実行と run_sog.py)。無ければ渡さず、字数で確かめる。
    check_output が count_tokens を受け取らない版では、この試験は失敗する (飛ばさない)。"""
    import run_sog as RS
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == 0
        with patched(P, "Tokens", Heavy):
            code, st = s.go("trial", f.url, n=2)
        assert code == 0 and st["counts"] == {"total": 2, "ok": 0, "ng": 2, "failed": 0}, st
        rej = P.read_lines(s.gen() / "texts.jsonl.rejected")
        assert [r["reason"] for r in rej] == ["長すぎる"] * 2 and all(r["extra"][-1].endswith(" トークン") for r in rej), rej
        assert P.read_json(s.gen() / "settings.json")["history"][-1]["token_mode"] == P.MEASURED
        code, st = s.go("trial", f.url, n=2)                                      # トークナイザが無ければ字数で確かめる
        assert code == 0 and st["counts"]["ok"] == 2 and len(s.keys()) == 2, st
        assert P.read_json(s.gen() / "settings.json")["history"][-1]["token_mode"] == P.ESTIMATED
        out = s.run.parent / "local" / "sog.jsonl"
        args = ["--src", str(s.src), "--graph", str(s.run / "graph"), "--selected", P.SELECTED, "--out", str(out),
                "--endpoint", f.url, "--model", "fake", "--limit", "3"]
        err = io.StringIO()
        with patched(P, "Tokens", Heavy), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            assert RS.main(args) == 0, err.getvalue()
        rej = P.read_lines(Path(str(out) + ".rejected"))
        assert [r["reason"] for r in rej] == ["長すぎる"] * 3 and all(r["extra"][-1].endswith(" トークン") for r in rej), rej
        assert P.read_json(Path(str(out) + ".settings.json"))["token_mode"] == P.MEASURED and not P.read_lines(out)


# ---------------------------------------------------------------- 実行したコードの記録
def test_code_is_recorded():
    """生成に使ったコード (コミット・読み込んだスクリプトの sha256・処理用イメージ) とモデルの実体を記録に残す。保存先の名前には入れない。"""
    a, b = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    old = os.environ.get("SOG_IMAGE")
    try:
        with Space() as s, Fake() as f:
            os.environ["SOG_IMAGE"] = a
            assert s.go("links")[0] == 0
            code = P.read_json(s.run / "links.json")["code"]
            assert code["image"] == a and code["commit"] == P.git_commit()
            assert code["commit"] is None if not (P.ROOT / ".git").exists() else re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", code["commit"]), code
            assert s.go("trial", f.url, n=2)[0] == 0
            settings = P.read_json(s.gen() / "settings.json")
            files = settings["code"]["files"]
            for name in ("scripts/augment/sog_pipeline.py", "scripts/augment/run_sog.py", "scripts/augment/sog_agent_jobs.py",
                         "scripts/augment/guards.py", "scripts/augment/sog_links.py", "scripts/prompts.py"):
                assert files.get(name) == L.sha256(P.ROOT / name), name
            assert all(n.startswith("scripts/") and ".." not in n for n in files), files
            assert s.gen().name == P.slug({k: settings[k] for k in ("model", "extra_body", "temperature", "max_tokens", "context_scope", "scripts")})
            os.environ["SOG_IMAGE"] = b                                   # イメージが変わっても、同じ生成結果に続きを書く
            assert s.go("generate", f.url)[0] == 0 and len(list((s.run / "gen").iterdir())) == 1 and len(s.keys()) == 12
            settings = P.read_json(s.gen() / "settings.json")
            assert settings["code"]["image"] == b and [h["code"]["image"] for h in settings["history"]] == [a, b], settings["history"]
            assert settings["served_model"] == {"id": "fake", "root": "models/fake-weights", "max_model_len": 32768}, settings["served_model"]
            assert s.go("export", gen=s.gen().name, name="code")[0] == 0
            rec = P.read_json(s.data / "CPT/code.sog.json")
            assert rec["gen"] == s.gen().name and rec["code"]["image"] == b and rec["generation"]["code"]["image"] == b
            assert rec["generation"]["served_model"]["root"] == "models/fake-weights"
            del os.environ["SOG_IMAGE"]
            assert P.code_info()["image"] is None
    finally:
        if old is None:
            os.environ.pop("SOG_IMAGE", None)
        else:
            os.environ["SOG_IMAGE"] = old


def test_git_commit_without_git():
    """処理用コンテナには git が無いので、.git の HEAD・refs・packed-refs を直接読む。"""
    a, b, c = "1" * 40, "2" * 40, "3" * 40
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "repo"
        g = root / ".git"
        (g / "refs/heads").mkdir(parents=True)
        (g / "HEAD").write_text("ref: refs/heads/main\n")
        (g / "packed-refs").write_text(f"# pack-refs with: peeled fully-peeled sorted\n{a} refs/heads/main\n^{c}\n{b} refs/heads/other\n")
        assert P.git_commit(root) == a
        (g / "refs/heads/main").write_text(b + "\n")                     # 個別の参照は packed-refs より優先する
        assert P.git_commit(root) == b
        (g / "HEAD").write_text(c + "\n")                                # 特定のコミットを取り出した状態
        assert P.git_commit(root) == c
        wt = Path(d) / "wt"                                              # worktree: .git は共通のフォルダの下を指すファイル
        (g / "worktrees/wt").mkdir(parents=True)
        (g / "worktrees/wt/HEAD").write_text("ref: refs/heads/other\n")
        (g / "worktrees/wt/commondir").write_text("../..\n")
        wt.mkdir()
        (wt / ".git").write_text(f"gitdir: {g / 'worktrees/wt'}\n")
        assert P.git_commit(wt) == b
        (g / "HEAD").write_text("ref: refs/heads/none\n")                # まだコミットの無い枝
        assert P.git_commit(root) is None
        assert P.git_commit(Path(d) / "none") is None


# ---------------------------------------------------------------- 出力・使い方
def test_orphan_record_is_replaced():
    """出力の中断で記録 (.sog.json) だけが残った名前は、記録を削除して出力する。データ (.jsonl) があれば上書きしない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=2)[0] == 0
        (s.data / "CPT").mkdir(parents=True)
        (s.data / "CPT/left.sog.json").write_text('{"name": "left", "output": {"rows": 99}}', encoding="utf-8")
        code, st = s.go("export", gen=s.gen().name, name="left")
        assert code == 0, st
        assert P.read_json(s.data / "CPT/left.sog.json")["output"]["rows"] == 2 == len(P.read_lines(s.data / "CPT/left.jsonl"))
        assert "前回の出力の中断で残った記録 left.sog.json を削除した" in worker_log(s)
        code, st = s.go("export", gen=s.gen().name, name="left")
        assert code == 1 and "既に存在する" in st["error"], st


def test_stop_during_export_leaves_no_file():
    """出力中に停止の指示があれば、記録 (.sog.json) を書く前と出力を置き換える前に止め、この実行のファイルを残さない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=2)[0] == 0
        cpt = s.data / "CPT"
        real_summarize, real_write = P.summarize, P.write_json

        def stop_after_summary(*args, **kw):
            out = real_summarize(*args, **kw)
            P.STOP.set()                                                          # 記録を書く前に停止の指示が届く
            return out

        def stop_after_record(path, value):
            real_write(path, value)
            if path.name.endswith(".sog.json"):
                P.STOP.set()                                                      # 記録を書いた後、出力を置き換える前に届く

        for name, value in (("summarize", stop_after_summary), ("write_json", stop_after_record)):
            (cpt / "x.sog.json").parent.mkdir(parents=True, exist_ok=True)
            (cpt / "x.sog.json").write_text('{"name": "x"}', encoding="utf-8")   # 前回の中断で残った記録
            with patched(P, name, value):
                code, st = s.go("export", gen=s.gen().name, name="x")
            assert code == 130 and st["phase"] == "stopped" and "export" not in st, (name, st)
            assert sorted(p.name for p in cpt.iterdir()) == [], (name, list(cpt.iterdir()))
        assert s.go("export", gen=s.gen().name, name="x")[0] == 0
        assert sorted(p.name for p in cpt.iterdir()) == ["x.jsonl", "x.sog.json"]


def test_export_lists_existing_results():
    """出力する生成結果が見つからないときは、既存の生成結果を挙げる。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == 0
        code, st = s.go("export", gen="nothing", name="x")
        assert code == 1 and "指定の生成結果 nothing がない" in st["error"] and "先にサンプル生成または全件生成" in st["error"], st
        assert s.go("trial", f.url, n=2)[0] == 0
        for kw, what in ((dict(gen="nothing"), "指定の生成結果 nothing がない"), (dict(model="other"), "現在の生成条件"), ({}, "指定されていない")):
            code, st = s.go("export", name="x", **kw)
            assert code == 1 and what in st["error"] and f"既存の生成結果 {s.gen().name}(採用 2 件)から、出力する生成結果を指定する。" in st["error"], (kw, st)
        assert s.go("export", name="x", model="fake")[0] == 0               # モデル名と現在の生成条件から決まる生成結果


def test_help_and_required_model():
    """--help に各動作の説明と既定値を出す。trial・generate・all では --model を必須にする。"""
    def parse(argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                P.parser().parse_args(argv)
                code = None
            except SystemExit as e:
                code = e.code
        return code, out.getvalue() + err.getvalue()

    old = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = "300"
    try:
        code, text = parse(["--help"])
        assert code == 0 and "--memory=4g" in text and all(w in text for w in ("links", "trial", "generate", "export", "all", "サンプル生成")), text
        code, text = parse(["trial", "--help"])
        assert code == 0 and "既定: 20" in text and "既定: http://localhost:8000/v1" in text and '既定: {"reasoning_effort": "low"}' in text, text
        code, text = parse(["export", "--help"])
        assert code == 0 and "指示文・検査のスクリプト" in text, text
        rest = {"trial": [], "generate": [], "all": ["--src", "c", "--name", "n", "--data-dir", "d"]}
        for action, extra in rest.items():
            code, text = parse([action, "--run", "r"] + extra)
            assert code == 2 and "--model" in text, (action, text)
        assert parse(["export", "--run", "r", "--name", "n", "--data-dir", "d"])[0] is None
    finally:
        if old is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = old


def test_examples_use_limited_container():
    """使い方の例は、学習コンソールと同じ制限 (メモリの上限・自分の利用者) の処理用コンテナで動かす形にする。"""
    import run_sog as RS
    for doc in (P.__doc__, RS.__doc__, __doc__):
        assert all(w in doc for w in ("docker run", "--memory=4g", "--memory-swap=4g", "--user")), doc[:300]
    assert "--network none" in P.__doc__ and "--network none" in __doc__ and "python3 scripts/augment/sog_pipeline.py links" in P.__doc__


def test_messages_have_no_space_before_parenthesis():
    """利用者に見せる文 (JobError・ログ・print など) では、括弧の前後に半角の空白を置かない。記録する文字列 (トークン数の
    数え方・不採用の理由・.sog.json の method) と、--help の説明は除く。"""
    import ast
    import run_sog as RS
    recorded = {P.MEASURED, P.ESTIMATED, "SoG (文書間の参照関係、1 ホップ、CoT)", "途中で切れた (出力の上限)", "本文なし (思考のみ)",
                "途中で終わった ("}
    assert RS.incomplete({"finish": "abort", "text": "x", "reasoning": False}) == "途中で終わった (abort)"
    for path in (HERE / "sog_pipeline.py", HERE / "run_sog.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = set()
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and body and isinstance(body[0], ast.Expr):
                skip.add(id(body[0].value))                                       # docstring
            if isinstance(node, ast.keyword) and node.arg in ("help", "description", "metavar"):
                skip.update(id(c) for c in ast.walk(node.value))
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ACTIONS" for t in node.targets):
                skip.update(id(c) for c in ast.walk(node.value))                  # --help の各動作の説明
        bad = [(c.lineno, c.value) for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, str)
               and id(c) not in skip and c.value not in recorded
               and re.search(r"[^\s] \(|\) [\u3040-\u30ff\u4e00-\u9fff]", c.value) and re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", c.value)]
        assert not bad, (path.name, bad)


def test_run_outside_outputs_sog_is_noted():
    """実行フォルダが outputs/sog の外にあるときは、学習との排他が効かないことを worker.log に残す。"""
    with Space() as s:
        assert s.go("links")[0] == 0 and "学習との排他" in worker_log(s)
        s.run = s.run.parent.parent / "outputs" / "sog" / "r1"
        assert s.go("links")[0] == 0 and "学習との排他" not in worker_log(s)


# ---------------------------------------------------------------- 照合の個別の試験
def test_selection_checks_without_digest():
    """選定ファイルのハッシュの記録が無い旧版でも、キーの重複・行番号・文書 ID を 1 つずつ確かめる。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        links = P.read_json(s.run / "links.json")
        links.pop("selected_sha256")
        P.write_json(s.run / "links.json", links)
        path = s.run / "graph" / P.SELECTED
        good, rows = path.read_bytes(), P.read_lines(path)
        a, b = rows[0]["chunks"]
        cases = ((rows[:1] + rows[:-1], "キーが重複"), ([{**rows[0], "chunks": [a, 10 ** 6]}] + rows[1:], "行番号が不正"),
                 ([{**rows[0], "chunks": [-1, b]}] + rows[1:], "行番号が不正"), ([{**rows[0], "chunks": [a, str(b)]}] + rows[1:], "行番号が不正"),
                 ([{**rows[0], "docs": rows[0]["docs"][::-1]}] + rows[1:], "文書 ID が一致しない"))
        for data, why in cases:
            write_rows(path, data)
            for action, url, kw in (("generate", f.url, {}), ("export", None, dict(name="bad", gen=s.gen().name))):
                code, st = s.go(action, url, **kw)
                assert code == 1 and why in st["error"], (why, action, st)
        assert sum(f.calls.values()) == 1 and not (s.data / "CPT").exists()
        path.write_bytes(good)
        assert s.go("export", name="good", gen=s.gen().name)[0] == 0


def test_generation_conditions_are_checked():
    """既存の生成結果と生成条件 (settings.json) が 1 項目でも違えば、続きを書かない。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        path = s.gen() / "settings.json"
        good = P.read_json(path)
        for k, v in (("temperature", 0.5), ("max_tokens", 100), ("context_scope", None), ("extra_body", {"reasoning_effort": "high"}),
                     ("scripts", {**good["scripts"], "guards.py": "0" * 64}), ("model", "other")):
            P.write_json(path, {**good, k: v})
            code, st = s.go("generate", f.url)
            assert code == 1 and "生成条件が異なる" in st["error"], (k, st)
        assert sum(f.calls.values()) == 1
        P.write_json(path, good)
        assert s.go("generate", f.url)[0] == 0 and len(s.keys()) == 12


def test_rejected_history_is_checked():
    """不採用の記録 (texts.jsonl.rejected) も、キーとチャンクペアを選定結果と照らす。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        rej, key = s.gen() / "texts.jsonl.rejected", s.keys()[0]
        pair = next(p for p in P.read_lines(s.run / "graph" / P.SELECTED) if P.key_of(p) == key)
        cases = (({"key": key, "reason": "x", "src_idxs": [0, 0]}, "チャンクペアが一致しない"),
                 ({"key": "h9-999999|cot", "reason": "x", "src_idxs": pair["chunks"]}, "チャンクペアが一致しない"),
                 ({"key": None, "reason": "x"}, "キー(key)がない"), (["配列の行"], "キー(key)がない"))
        for row, why in cases:
            write_rows(rej, [row])
            for action, url, kw in (("export", None, dict(name="bad", gen=s.gen().name)), ("generate", f.url, {})):
                code, st = s.go(action, url, **kw)
                assert code == 1 and why in st["error"], (row, action, st)
        assert sum(f.calls.values()) == 1 and not (s.data / "CPT").exists()


def test_export_checks_recorded_settings():
    """出力の前に、記録の生成条件 (モデル名・エンドポイント・追加のリクエスト設定) を確かめる。"""
    with Space() as s, Fake() as f:
        assert s.go("links")[0] == s.go("trial", f.url, n=1)[0] == 0
        path = s.gen() / "settings.json"
        good = P.read_json(path)
        for change, why in (({"model": ""}, "モデル名または LLM エンドポイントの記録がない"), ({"endpoint": None}, "モデル名または LLM エンドポイントの記録がない"),
                            ({"extra_body": {"max_completion_tokens": 10}}, "追加のリクエスト設定"), ({"extra_body": []}, "追加のリクエスト設定")):
            P.write_json(path, {**good, **change})
            code, st = s.go("export", gen=s.gen().name, name="bad")
            assert code == 1 and why in st["error"], (change, st)
        assert not (s.data / "CPT/bad.jsonl").exists()
        P.write_json(path, good)
        assert s.go("export", gen=s.gen().name, name="bad")[0] == 0


# ---------------------------------------------------------------- run_sog.py (常駐の LLM で書かせる)
def test_run_sog_resume_conditions():
    """run_sog.py は生成条件を記録し、違う条件では既存の出力に書き足さない。書きかけの末尾は修復してから続ける。"""
    import run_sog as RS
    with Space() as s:
        assert s.go("links")[0] == 0
        first = P.read_lines(s.run / "graph" / P.SELECTED)[0]
        bad = tuple(first["docs"])
        with Fake(lambda d, n: "bad" if n == 1 and d == bad else "ok") as f, Fake() as other:
            out = s.run.parent / "local" / "sog.jsonl"
            rej, note = Path(str(out) + ".rejected"), Path(str(out) + ".settings.json")
            base = ["--src", str(s.src), "--graph", str(s.run / "graph"), "--selected", P.SELECTED, "--out", str(out),
                    "--endpoint", f.url, "--model", "fake", "--concurrency", "2"]

            def go(*extra):
                o, e = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
                    code = RS.main(base + list(extra))
                return code, e.getvalue()

            assert go("--limit", "5")[0] == 0
            ok, ng = P.read_lines(out), P.read_lines(rej)
            assert len(ok) == 4 and len(ng) == 1 and ng[0]["finish_reason"] == "stop" and ng[0]["src_idxs"] == first["chunks"], (ok, ng)
            C = [json.loads(l) for l in open(s.src, encoding="utf-8")]
            assert all(r["sections"] == [C[i]["section"] for i in r["src_idxs"]] for r in ok), ok
            cond = P.read_json(note)
            assert (cond["model"], cond["endpoint"], cond["temperature"], cond["max_tokens"]) == ("fake", f.url, 0.7, 8000) and cond["code"]["files"], cond
            calls = sum(f.calls.values())
            for extra in (("--temperature", "0.5"), ("--max-tokens", "100"), ("--extra-body", '{"top_p": 0.9}'), ("--model", "other"),
                          ("--endpoint", other.url)):
                code, err = go(*extra)
                assert code == 1 and "生成条件が異なる" in err, (extra, err)
            assert sum(f.calls.values()) == calls and not other.calls
            for p in (out, rej):                                          # 強制終了で書きかけになった末尾
                with open(p, "a", encoding="utf-8") as fh:
                    fh.write('{"key": "h1_ref-0000')
            assert go()[0] == 0
            keys = [r["key"] for r in P.read_lines(out)]
            assert len(keys) == len(set(keys)) == 12 and len(P.read_lines(rej)) == 1, keys
            note.unlink()                                                 # 生成条件の記録が無い旧版の出力は、モデル名だけを照らす
            code, err = go("--model", "other")
            assert code == 1 and "モデル(fake)が --model と異なる" in err, err
            code, err = go("--temperature", "0.5")
            assert code == 0 and "モデル名だけを照合した" in err and P.read_json(note)["temperature"] == 0.5, err
            rows = P.read_lines(out)
            rows[0]["src_idxs"] = [0, 0]
            write_rows(out, rows)
            code, err = go("--temperature", "0.5")
            assert code == 1 and "チャンクが一致しない" in err, err
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    RS.main(base + ["--extra-body", '{"model": "x"}'])
                raise AssertionError("指定できない項目を受け付けた")
            except SystemExit as e:
                assert e.code == 2


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    only, n = sys.argv[1:], 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            t = time.time(); fn(); n += 1
            print(f"OK {name} ({time.time() - t:.1f} 秒)", flush=True)
    print(f"{n} 件の試験が通った")
