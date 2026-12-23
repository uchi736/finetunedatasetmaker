#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の参照リンク (sog_links.py) と一括実行 (sog_pipeline.py) の試験 (2026-12-20)。

架空の小さなコーパスと偽物の LLM の窓口で動かす。本物の LLM には要求しない。
  docker run --rm --memory=4g --network none --user 1000:1000 -v "$PWD:$PWD:ro" -w "$PWD" cpt-pipeline-augment:dev \\
      python3 scripts/augment/test_sog_pipeline.py
"""
from __future__ import annotations

import collections
import http.server
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sog_links as L  # noqa: E402
import sog_pipeline as P  # noqa: E402

P.ERROR_WAIT_S, P.LOCK_WAIT_S = 0.01, 0.5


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


def marked(text, others=("AB-101", "AB-102")):
    """文書 AB-103 の本文 text を、ほかの文書の目録と一緒に読み替えた結果。"""
    C = [{"doc": d, "section": f"{d} > 名 > {k}. 節", "text": f"[{d} > 名 > {k}. 節]\n{k}. 節\n\n本文。"} for d in others for k in (1, 2, 3)]
    C.append({"doc": "AB-103", "section": "AB-103 > 名 > 1. 節", "text": f"[AB-103 > 名 > 1. 節]\n{text}"})
    rows, _ = L.mark_sections(L.to_rows(C, list(range(len(C)))))
    return rows[-1]["text"].split("\n", 1)[1]


class Fake:
    """偽物の OpenAI 互換の窓口。behave(文書の組, 何回目か) が "ok" / "bad" / "length" / "500" / "hang" を返す。"""

    def __init__(self, behave=lambda docs, n: "ok", delay=0.0):
        self.calls, self.peak, self.now, lock, fake = collections.Counter(), 0, 0, threading.Lock(), self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, code, value):
                data = json.dumps(value).encode()
                self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                self.reply(200, {"data": [{"id": "fake"}]})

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
                    a, b = docs
                    text = (f"{a} は、許容値を {b} に定めたとおりとしている。{b} は許容値を定める規程である。\n\n"
                            f"問: {a} の許容値はどの規程によるか。\n推論:\n1. {a} は {b} を参照する。\n答え: {b} による。")
                    if how == "bad":
                        text = text.replace(b, "別の規程")
                    self.reply(200, {"choices": [{"message": {"content": text}, "finish_reason": "length" if how == "length" else "stop"}]})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with lock:
                        fake.now -= 1

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.srv.shutdown(); self.srv.server_close()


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
            args += ["--" + k.replace("_", "-"), str(v)]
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
            assert s.go("export", model="fake", name=bad)[0] == 1, bad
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
        for text in ("AB-102.md\n", "AB-102,AB-105\n", ""):                                    # 1 つも合わない一覧では始めない
            h.write_text(text, encoding="utf-8")
            code, st = s.go("links", holdout=h)
            assert code == 1 and "一致するものがない" in st["error"], st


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
            assert code == 1 and key in st["error"] and "指定できない項目" in st["error"] and not a.calls, st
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
        for name in ("texts.jsonl", "texts.jsonl.rejected"):                              # 途中の行の破損は、どちらの記録でも止める
            p = s.gen() / name
            keep = p.read_bytes()
            p.write_bytes(b"".join(lines[:2]) + b'{"key": "broken\n' + b"".join(lines[2:]))
            for action, url, kw in (("export", None, dict(name="mid", gen=s.gen().name)), ("generate", f.url, {})):
                code, st = s.go(action, url, **kw)
                assert code == 1 and f"{name} の 3 行目" in st["error"] and "削除" in st["error"], (name, action, st)
            assert not (s.data / "CPT/mid.jsonl").exists()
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
        code, st = s.go("generate", up.url)
        assert code == 1 and "settings.json" in st["error"] and "「新規作成」" in st["error"], st


def test_guards_on_state():
    with Space() as s, Fake() as f:
        assert "先に参照関係" in s.go("generate", f.url)[1]["error"]
        s.go("links"); s.go("trial", f.url, n=2)
        assert s.go("links")[0] == 0                                         # 同じ入力なら作り直さない
        s.go("trial", f.url, n=2, extra_body="{}")                           # 設定を変えると別のフォルダ
        assert len(list((s.run / "gen").iterdir())) == 2
        s.put(corpus(8))
        assert "更新されている" in s.go("generate", f.url)[1]["error"]
        assert "別のコーパス" in s.go("links")[1]["error"]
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


def test_no_references():
    with Space() as s, Fake() as f:
        C = [{**c, "text": re.sub(r"本規程の許容値は、.*", "許容値は別に定める。", c["text"])} for c in corpus(3)]
        s.put(C)
        assert s.go("links")[0] == 0 and P.read_json(s.run / "links.json")["pairs"] == 0
        assert "チャンクペアがない" in s.go("generate", f.url)[1]["error"]


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    only, n = sys.argv[1:], 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            t = time.time(); fn(); n += 1
            print(f"OK {name} ({time.time() - t:.1f} 秒)", flush=True)
    print(f"{n} 件の試験が通った")
