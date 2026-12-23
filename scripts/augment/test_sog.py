#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の部品の試験 (架空の小さなコーパスで動かす。LLM・埋め込みの窓口は使わない) (2026-12-18)。

  python3 scripts/augment/test_sog.py      # グラフ・探索・二次抽出・参照の経路 (numpy だけで動く)
  docker run ... cpt-pipeline-augment:dev python3 scripts/augment/test_sog.py   # 生成の仕事の作成と回収の検査も行う
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sog_graph as SG  # noqa: E402


def corpus():
    """3 文書 × 3 チャンク。A の 1 は B を参照する。"""
    C = []
    for d in ("SDB-A001", "SDB-B002", "SDB-C003"):
        for k in range(1, 4):
            C.append({"doc": d, "title": d, "section": f"{d} > 名前 > {k}. 項{k}",
                      "text": f"[{d} > 名前 > {k}. 項{k}]\n{k}. 項{k}\n\n本文 {d} {k}。"})
    C[0]["text"] += "給水ポンプの余裕率は SDB-B002 の 2 による。"
    C[4]["text"] += "給水ポンプの余裕率は 12.5 % とする。"           # B の 2
    C[7]["text"] += "給水ポンプと汽室胴の関係を示す。"               # C の 2
    C[8]["text"] += "汽室胴の板厚は 25 mm 以上とする。"
    return C


ENTS = [{"idx": 0, "entities": ["給水ポンプ", "余裕率", "SDB-B002"]},
        {"idx": 4, "entities": ["給水ポンプ", "余裕率"]},
        {"idx": 7, "entities": ["給水ポンプ", "汽室胴"]},
        {"idx": 8, "entities": ["汽室胴", "板厚"]},
        {"idx": 1, "entities": ["項2だけの語"]}]

# corpus() のチャンク 0 と 4 (SDB-A001 の 1 → SDB-B002 の 2) の組で、検査を通る CoT の文章
GOOD = ("SDB-A001 は給水ポンプの余裕率を SDB-B002 の 2 に委ねている。SDB-B002 では給水ポンプの余裕率を 12.5 % と定めており、"
        "両方を読むと余裕率の値が決まる。\n\n問: 給水ポンプの余裕率はいくつか。\n推論:\n1. SDB-A001 は SDB-B002 の 2 による。\n"
        "2. SDB-B002 は 12.5 % と定める。\n答え: 12.5 % である。")


def ref_corpus():
    """参照の内訳を確かめる 4 文書 × 2 チャンク。チャンク 0 は、節への参照 (読み替えあり)・文書だけの参照・目録に無い節への参照・
    手元に無い文書への参照・取り置く文書 (DS-07) への参照を持つ。チャンク 3 (AB-102 の 2) は、チャンク 0 の参照先である。"""
    def ch(d, k, t, body):
        return {"doc": d, "title": d, "section": f"{d} > 規程 > {k}. {t}", "text": f"[{d} > 規程 > {k}. {t}]\n{k}. {t}\n\n{body}"}
    return [ch("AB-101", 1, "適用範囲", "許容値は AB-102 の 2 による。記録は AB-103 による。手続は AB-102 の 9 による。"
                                    "材料は XY-900 の 4 による。保管は DS-07 の 1 による。"),
            ch("AB-101", 2, "許容値", "許容値は 20 mm とする。"),
            ch("AB-102", 1, "適用範囲", "本規程の手順は AB-101 の 2 による。点検は AB-103 による。"),
            ch("AB-102", 2, "許容値", "許容値は 30 mm とする。"),
            ch("AB-103", 1, "適用範囲", "記録は AB-102 の 1 による。"),
            ch("AB-103", 2, "記録", "記録は 5 年間保管する。"),
            ch("DS-07", 1, "保管", "保管は AB-101 の 1 による。"),
            ch("DS-07", 2, "期間", "期間は 3 年とする。")]


def summary(g: dict) -> dict:
    """build の結果のうち、組・一覧・件数の内訳。"""
    return {"pairs": [(p["a"], p["b"]) for p in g["pairs"]], "links": [tuple(x) for x in g["links"]], "idx": g["idx"], "docs": g["docs"],
            "covered": g["covered"], "unresolved": [(u["source"], u["target"], u["locator"]) for u in g["unresolved"]],
            "marked": g["marked"], "document_only": g["document_only"], "external": g["external"], "to_held": g["to_held"]}


def emb(n, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, 8)).astype(np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def test_norm_and_keep():
    assert SG.norm_entity(" 「ＳＤＢ－Ｇ００１」 ") == "sdb-g001"
    keep, drop = SG.keep_in_text(["給水ポンプ", "ありえない語", "12.5", "給水 ポンプ"], "給水ポンプの余裕率は 12.5 % とする。")
    assert keep == ["給水ポンプ"] and "ありえない語" in drop and "12.5" in drop, (keep, drop)
    assert SG.parse_entities('前置き ["a", "b"] 後') == ["a", "b"]
    assert SG.parse_entities('["a", "b"') == ["a", "b"]          # 壊れた JSON でも拾う


def test_graph_and_traverse():
    C = corpus()
    G = SG.Graph(ENTS, C, set(range(len(C))))
    assert G.chunks_of["給水ポンプ"] == {0, 4, 7}
    assert "汽室胴" in G.nb["給水ポンプ"] and "板厚" not in G.nb["給水ポンプ"]
    E = emb(len(C)); S = E @ E.T
    paths = SG.traverse(G, S, "余裕率", 0, depth=2, width=2, cross_doc=True, rng=random.Random(0))
    assert paths, "経路が無い"
    for p in paths:
        docs = [G.doc[c] for _, c, _ in p]
        assert len(set(docs)) == len(docs), f"文書をまたいでいない: {docs}"
        assert p[0] == ("余裕率", 0, 1.0)
        for k in range(1, len(p)):                 # 橋のエンティティは前のエンティティの隣で、そのチャンクに現れる
            e, c, _ = p[k]
            assert e in G.nb[p[k - 1][0]] and c in G.chunks_of[e]
    hop2 = [p for p in paths if len(p) == 3]
    assert any(c == 8 for p in hop2 for _, c, _ in p) or not hop2
    # 類似度の上位 W: width=1 なら各段で 1 個
    p1 = SG.traverse(G, S, "余裕率", 0, depth=1, width=1, cross_doc=True, rng=random.Random(0))
    assert len(p1) == 1


def test_cross_doc_any():
    C = corpus()
    ents = ENTS + [{"idx": 2, "entities": ["余裕率"]}]                 # 同じ文書 A の別のチャンク
    G = SG.Graph(ents, C, set(range(len(C))))
    E = emb(len(C)); S = E @ E.T
    req = SG.traverse(G, S, "給水ポンプ", 0, 1, 10, True, random.Random(0))
    anyd = SG.traverse(G, S, "給水ポンプ", 0, 1, 10, False, random.Random(0))
    assert all(G.doc[p[1][1]] != "SDB-A001" for p in req)
    assert any(G.doc[p[1][1]] == "SDB-A001" for p in anyd)


def test_secondary_sampling():
    rng = random.Random(1)
    ents = [f"e{i}" for i in range(30)]
    ent_chunks = {e: [i % 20] for i, e in enumerate(ents)}
    paths = [{"entities": [rng.choice(ents), rng.choice(ents)], "chunks": [rng.randrange(20), rng.randrange(20)]} for _ in range(60)]
    subs = SG.secondary_sampling(paths, ent_chunks, n_chunks=20, r=1.0, l=10, rng=random.Random(0))
    n_cot = sum(len(s["cot"]) for s in subs)
    assert n_cot == len(paths), "すべての経路がどれかの束に入る (Algorithm 1)"
    assert all(len(s["cot"]) <= 10 for s in subs)
    assert any(s["cc"] for s in subs), "網羅率が届かない束では CC の組ができる"
    for s in subs:
        for cc in s["cc"]:
            assert cc["chunks"][0] != cc["chunks"][1]
    # 1 つ目の束は、使用回数の少ないエンティティの経路から取る: 最初の 2 本は互いに別のエンティティ
    first = subs[0]["cot"][:2]
    assert not set(first[0]["entities"]) & set(first[1]["entities"]) or len(ents) < 4
    # max_subsets で止まる、with_cc=False なら CC を作らない
    assert len(SG.secondary_sampling(paths, ent_chunks, 20, 1.0, 10, random.Random(0), max_subsets=2)) == 2
    assert not any(s["cc"] for s in SG.secondary_sampling(paths, ent_chunks, 20, 1.0, 10, random.Random(0), with_cc=False))


def test_ref_paths():
    C = corpus()
    G = SG.Graph(ENTS, C, set(range(len(C))))
    E = emb(len(C)); S = E @ E.T
    pat = re.compile(r"(?P<doc>SDB-[A-Z]\d{3})(?:\s*の\s*(?P<sec>\d+))?")
    refs = SG.find_refs(C[0]["text"], pat)
    assert ("SDB-B002", "2") in refs and refs.count(("SDB-A001", None)) == 1, refs   # パンくずの行は見ない (本文の 1 回だけ)
    assert SG.find_refs("[SDB-A001 > x]\n本文", pat) == []
    ps = SG.ref_paths(G, S, pat, depth=2, width=2)
    assert [[c for _, c, _ in p] for p in ps] == [[0, 4]], "参照の先の項 (B の 2) だけに進む"
    assert ps[0][1][0] == "SDB-B002 の 2"


def test_cli_paths_select():
    """paths と select をコマンドとして通す (埋め込みは乱数で作る)。"""
    C = corpus()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); src = d / "c.jsonl"; work = d / "g"; work.mkdir()
        src.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in C), encoding="utf-8")
        (work / "entities.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ENTS), encoding="utf-8")
        np.save(work / "emb.npy", emb(len(C)))
        (d / "held.txt").write_text("SDB-C003\n", encoding="utf-8-sig")
        py = sys.executable
        subprocess.run([py, str(HERE / "sog_graph.py"), "paths", "--src", str(src), "--work", str(work), "--docs-exclude", str(d / "held.txt")],
                       check=True, capture_output=True)
        ps = [json.loads(l) for l in open(work / "paths_h1.jsonl")]
        assert ps and all("SDB-C003" not in p["docs"] for p in ps), "取り置きの文書が経路に入っている"
        subprocess.run([py, str(HERE / "sog_graph.py"), "select", "--work", str(work), "--hop", "1", "--src", str(src)],
                       check=True, capture_output=True)
        sel = [json.loads(l) for l in open(work / "selected_h1.jsonl")]
        assert {p["pid"] for p in sel if p["type"] == "cot"} == {p["pid"] for p in ps}


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} にならない: {fn.__name__}{args}")


def test_holdout_list_readers():
    """除外一覧の読み方は sog_links (画面の SoG)・sog_graph で同じ (holdout.read_doc_list): BOM・# の注記・区切り。
    コーパスの文書 ID は必須 (渡さないと、空白や「,」を含む文書 ID の行が区切られて、その文書が除外されない)"""
    import sog_links as L
    C = corpus() + [{"doc": "SDB-D 004", "title": "空白を含む文書", "section": "", "text": "本文 D。"},
                    {"doc": "SDB-E005,改訂", "title": "「,」を含む文書", "section": "", "text": "本文 E。"}]
    docs = {c["doc"] for c in C}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "held.txt"
        p.write_text("\ufeff# 評価用に取り置く文書\n  # 字下げした注記\n\nSDB-C003  # 行末の注記\nSDB-D 004\nSDB-E005,改訂\n", encoding="utf-8")
        assert L.load_holdout(p, docs) == {"SDB-C003", "SDB-D 004", "SDB-E005,改訂"} == SG.excluded_docs(str(p), C)
        # 文書 ID を渡さない呼び方はできない (区切って読む既定を残さない)
        raises(TypeError, L.load_holdout, p)
        raises(TypeError, L.load_holdout, p, None)
        raises(TypeError, L.load_holdout, "", None)
        raises(TypeError, SG.excluded_docs, str(p))
        raises(TypeError, SG.excluded_docs, str(p), None)
        p.write_text("SDB-A001 SDB-C003\n", encoding="utf-8")                               # 1 行に空白区切りで複数
        assert L.load_holdout(p, docs) == {"SDB-A001", "SDB-C003"} == SG.excluded_docs(str(p), C)
        p.write_text("# 注記だけ\n", encoding="utf-8")
        assert L.load_holdout(p, docs) == set()
        assert L.load_holdout("", docs) == set() == SG.excluded_docs("", C)


def run_graph(cmd: str, work: Path, src: Path, held: Path | None, *extra: str) -> subprocess.CompletedProcess:
    args = [sys.executable, str(HERE / "sog_graph.py"), cmd, "--src", str(src), "--work", str(work), *extra]
    if held is not None:
        args += ["--docs-exclude", str(held)]
    return subprocess.run(args, capture_output=True, text=True)


def test_cli_docs_exclude_checks():
    """sog_graph の除外一覧 (paths・extract-make・extract): 空・注記だけ・1 つも一致しない・全文書を覆う・読めない一覧では止める。
    一部が一致しなければ警告して続ける"""
    C = corpus()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); src = d / "c.jsonl"; work = d / "g"; work.mkdir(); held = d / "held.txt"
        src.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in C), encoding="utf-8")
        (work / "entities.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ENTS), encoding="utf-8")
        np.save(work / "emb.npy", emb(len(C)))
        stops = {"": "文書 ID がない", "\ufeff\n# 注記だけ\n  \n": "文書 ID がない",
                 "SDB-C03\n": "一致するものがない", "ＳＤＢ－Ｃ００３\n": "一致するものがない", "SDB-C003#評価用\n": "一致するものがない",
                 "SDB-A001\nSDB-B002\nSDB-C003\n": "対象の文書がなくなる"}
        ents_before = (work / "entities.jsonl").read_bytes()
        # extract は止まらなければ LLM エンドポイントへ送るので、届かない宛先と 1 チャンクの上限を付ける
        no_llm = ("--endpoint", "http://127.0.0.1:9/v1", "--limit", "1", "--timeout", "1")
        for text, msg in stops.items():
            held.write_text(text, encoding="utf-8")
            for cmd, extra in (("paths", ()), ("extract-make", ()), ("extract", no_llm)):
                r = run_graph(cmd, work, src, held, *extra)
                assert r.returncode != 0 and msg in r.stderr and "Traceback" not in r.stderr, (text, cmd, r.returncode, r.stderr)
        assert not (work / "paths_h1.jsonl").exists() and not list((work / "extract_jobs").glob("*.md")), "止めたのに書き出している"
        assert (work / "entities.jsonl").read_bytes() == ents_before, "止めたのに抽出の結果を書き換えている"
        held.write_bytes("SDB-C003\n".encode("cp932") + "評価用\n".encode("cp932"))                 # UTF-8 でない
        r = run_graph("paths", work, src, held)
        assert r.returncode != 0 and "UTF-8" in r.stderr and "Traceback" not in r.stderr, r.stderr
        r = run_graph("paths", work, src, d / "nai.txt")
        assert r.returncode != 0 and "読み込めない" in r.stderr and "Traceback" not in r.stderr, r.stderr
        # 一部だけ一致しない: 警告して続け、一致した文書は外す
        held.write_text("# 評価用\nSDB-C003\nSDB-X999\n", encoding="utf-8")
        r = run_graph("paths", work, src, held)
        assert r.returncode == 0 and "1 件がコーパスの文書と一致しない" in r.stderr and "SDB-X999" in r.stderr, r.stderr
        ps = [json.loads(l) for l in open(work / "paths_h1.jsonl")]
        assert ps and all("SDB-C003" not in p["docs"] for p in ps)
        r = run_graph("extract-make", work, src, held, "--per-job", "100")
        jobs = "".join(f.read_text(encoding="utf-8") for f in (work / "extract_jobs").glob("*.md"))
        assert r.returncode == 0 and jobs and not {int(x) for x in re.findall(r"^## チャンク (\d+)$", jobs, re.M)} & {6, 7, 8}, r.stderr
        # 注記つきの一覧は警告を出さない
        held.write_text("# 評価用に取り置く文書\nSDB-C003  # 評価用\n", encoding="utf-8")
        r = run_graph("paths", work, src, held)
        assert r.returncode == 0 and "注意" not in r.stderr, r.stderr


def test_build_default_unchanged():
    """build の既定 (skip_chunks を渡さない・空) は従来と同じ結果になる。取り置く文書は参照元にも参照先にも使わず、
    その文書への参照は to_held に数える。"""
    import sog_links as L
    C = ref_corpus()
    full = summary(L.build(C))
    assert full == {"pairs": [(0, 3), (0, 6), (2, 1), (4, 2)], "links": [(0, 3), (0, 6), (2, 1), (4, 2), (6, 0)], "idx": list(range(8)),
                    "docs": 4, "covered": 6, "unresolved": [(0, "AB-102", "9 項")], "marked": 6, "document_only": 2, "external": 1,
                    "to_held": 0}, full
    g = L.build(C, {"DS-07"})
    assert summary(g) == {"pairs": [(0, 3), (2, 1), (4, 2)], "links": [(0, 3), (2, 1), (4, 2)], "idx": [0, 1, 2, 3, 4, 5], "docs": 3,
                          "covered": 5, "unresolved": [(0, "AB-102", "9 項")], "marked": 5, "document_only": 2, "external": 1,
                          "to_held": 1}, summary(g)
    assert L.build(C, {"DS-07"}, True, frozenset()) == L.build(C, {"DS-07"}, skip_chunks=set()) == L.build(C, {"DS-07"}, skip_chunks=[]) == g
    assert L.build(C, {"DS-07"}, False) == L.build(C, {"DS-07"}, False, skip_chunks=frozenset())


def test_build_skip_chunks():
    """skip_chunks のチャンク (評価用のチャンクと本文が重なるもの) は、取り置く文書のチャンクと同じく参照元にも参照先にも使わない。
    そのチャンクの中の参照と読み替えは、組・一覧・件数の内訳 (marked・document_only・external・to_held) のどれにも数えない。
    そのチャンクへの参照は組にならず、一覧と内訳にも加えない。目録には残す。"""
    import sog_links as L
    C, held = ref_corpus(), {"DS-07"}
    base = L.build(C, held)
    # 参照元のチャンク 0 を外す: 0 からの組と、0 の参照 (読み替え 3・文書だけ 1・手元に無い文書 1・取り置く文書 1・目録に無い節 1) が消える
    g = summary(L.build(C, held, skip_chunks={0}))
    assert g == {"pairs": [(2, 1), (4, 2)], "links": [(2, 1), (4, 2)], "idx": [1, 2, 3, 4, 5], "docs": 3, "covered": 3, "unresolved": [],
                 "marked": 2, "document_only": 1, "external": 0, "to_held": 0}, g
    # 参照先のチャンク 3 を外す: 0 → 3 の組だけが消え、0 のほかの参照の内訳は変わらない
    g = summary(L.build(C, held, skip_chunks={3}))
    assert g == {**summary(base), "pairs": [(2, 1), (4, 2)], "links": [(2, 1), (4, 2)], "idx": [0, 1, 2, 4, 5], "covered": 3}, g
    # 外したチャンクへの参照は、取り置く文書への参照 (to_held) にも数えない。外したチャンクの読み替えも数えない
    g = summary(L.build(C, skip_chunks={6, 7}))
    assert g["to_held"] == 0 and g["pairs"] == [(0, 3), (2, 1), (4, 2)] and g["docs"] == 3 and g["marked"] == 5, g
    # 組・対象のチャンク・一覧は、既定の結果から外したチャンクを除いたものと一致する (どのチャンクを外しても)。
    # 参照先の文書のチャンクをすべて外しても、目録には残るので、その文書への参照は結べない参照として一覧に出ない
    for skip in [{k} for k in range(len(C))] + [{0, 2}, {1, 4}, {2, 3}, set(range(len(C)))]:
        g = L.build(C, held, skip_chunks=skip)
        pairs = [p for p in base["pairs"] if p["a"] not in skip and p["b"] not in skip]
        idx = [i for i in base["idx"] if i not in skip]
        assert g["pairs"] == pairs and g["idx"] == idx and g["docs"] == len({C[i]["doc"] for i in idx}), skip
        assert g["links"] == [x for x in base["links"] if x[0] not in skip and x[1] not in skip], skip
        assert g["covered"] == len({i for p in pairs for i in (p["a"], p["b"])}), skip
        assert g["unresolved"] == [u for u in base["unresolved"] if u["source"] not in skip], (skip, g["unresolved"])


def test_collect_rows():
    """エージェントの回収 (collect) の採用行は、経路のチャンクの節 (sections) を持つ (sog_pipeline.py・run_sog.py の出力と同じ列)。"""
    try:
        import sog_agent_jobs as J
    except ModuleNotFoundError as e:
        print(f"  ({e.name} が無いので回収の試験は飛ばす。コンテナで流す)")
        return False
    C = corpus()
    good = {"pid": "h1-000001", "type": "cot", "hop": 1, "chunks": [0, 4], "labels": ["余裕率", "給水ポンプ"], "link": "cooc", "subset": 0}
    bad = {**good, "pid": "h1-000002", "chunks": [0, 7]}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); run = d / "run"; src = d / "c.jsonl"
        src.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in C), encoding="utf-8")
        (run / "jobs").mkdir(parents=True); (run / "out" / "job_0001").mkdir(parents=True)
        (run / "paths.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in (good, bad)), encoding="utf-8")
        (run / "jobs" / "job_0001.md").write_text("- 鍵: h1-000001|cot\n- 鍵: h1-000002|cot\n", encoding="utf-8")
        for p in (good, bad):
            (run / "out" / "job_0001" / f"{p['pid']}.txt").write_text(f"{J.SEP} {p['pid']}|cot\n{GOOD}\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            J.cmd_collect(argparse.Namespace(run=str(run), src=str(src), model="test-model"))
        acc = [json.loads(l) for l in open(run / "sog_agent.jsonl", encoding="utf-8")]
        rej = [json.loads(l) for l in open(run / "sog_agent.jsonl.rejected", encoding="utf-8")]
        assert [r["key"] for r in acc] == ["h1-000001|cot"] and [r["key"] for r in rej] == ["h1-000002|cot"], (acc, rej)
        r = acc[0]
        assert r["sections"] == [C[0]["section"], C[4]["section"]] and r["src_idxs"] == [0, 4], r
        assert r["docs"] == ["SDB-A001", "SDB-B002"] and r["kind"] == "sog_cot" and r["text"] == GOOD, r
    return True


def test_dummy_scorers_read_holdout_with_corpus_ids():
    """架空の規程の採点 (scripts/dummy の score_sog_links.py・sog_path_check.py) も、除外一覧をコーパスの文書 ID と照らして読む
    (空白を含む文書 ID の文書を区切らずに外す)。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("sog_path_check", HERE.parent / "dummy" / "sog_path_check.py")
    K = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(K)
    except ModuleNotFoundError as e:
        print(f"  ({e.name} が無いので架空の規程の採点の試験は飛ばす。コンテナで流す)")
        return False
    def ch(d, k, t, body):
        return {"doc": d, "title": d, "section": f"{d} > 規程 > {k}. {t}", "text": f"[{d} > 規程 > {k}. {t}]\n{k}. {t}\n\n{body}"}
    # 採点は規則のままの読み方でも組を数えるので、規則だけで読める「の 2 項」で書く。AB 104 (文書 ID に空白) を取り置く
    C = [ch("AB-101", 1, "適用範囲", "許容値は AB-102 の 2 項による。"), ch("AB-101", 2, "許容値", "許容値は 20 mm とする。"),
         ch("AB-102", 1, "適用範囲", "本規程の手順は AB-101 の 2 項による。"), ch("AB-102", 2, "許容値", "許容値は 30 mm とする。"),
         ch("AB 104", 1, "適用範囲", "許容値は AB-102 の 2 項による。"), ch("AB 104", 2, "許容値", "許容値は 40 mm とする。")]
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); (d / "ledger").mkdir()
        (d / "holdout_docs.txt").write_text("# 評価用に取り置く文書\nAB 104\n", encoding="utf-8")
        assert K.held_docs(d / "holdout_docs.txt", C) == {"AB 104"}
        (d / "corpus_md_fig.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in C), encoding="utf-8")
        (d / "ledger" / "a.yaml").write_text(
            "".join(f"---\ndoc: {a}\nsections:\n  - sec: 1\n    facts:\n      - id: f{k}\n        type: ref\n        to: \"{b}#2\"\n"
                    for k, (a, b) in enumerate((("AB-101", "AB-102"), ("AB-102", "AB-101")))), encoding="utf-8")
        r = subprocess.run([sys.executable, str(HERE.parent / "dummy" / "score_sog_links.py"), "--data", str(d)], capture_output=True, text=True)
        assert r.returncode == 0 and "Traceback" not in r.stderr, (r.returncode, r.stderr[-800:])
        res = json.loads(r.stdout)["結果"]["節番号を読み替え"]
        assert res["チャンク"] == 4 and res["文書"] == 2 and res["組"] == 2 and res["適合率"] == res["再現率"] == 1.0, res
    return True


def test_jobs_and_check():
    """生成の仕事の作成と回収の検査 (run_spa を読み込める環境でだけ)。"""
    try:
        import sog_agent_jobs as J
    except ModuleNotFoundError as e:
        print(f"  ({e.name} が無いので生成の仕事の試験は飛ばす。コンテナで流す)")
        return False
    C = corpus()
    path = {"pid": "h1-000001", "type": "cot", "hop": 1, "chunks": [0, 4], "labels": ["余裕率", "給水ポンプ"], "link": "cooc"}
    prompt = J.build_prompt(C, path)
    assert "因果" in prompt and "断片 2" in prompt and "SDB-B002" in prompt and "定めの読み方" in prompt
    good = GOOD
    t, note, _ = J.check_output(C, path, good)
    assert t is not None, note
    t, note, _ = J.check_output(C, path, good.replace("12.5", "15.0"))
    assert t is None and note == "原文に無い数値", note
    t, note, _ = J.check_output(C, path, good.replace("SDB-A001 は", "この規定は").replace("SDB-A001", "本規定"))
    assert t is None and note == "断片の文書に触れていない", note
    t, note, _ = J.check_output(C, path, good.split("\n\n問")[0] + "。" * 3)
    assert t is None and note == "問いと答えが無い", note
    t, note, _ = J.check_output(C, path, good.replace("両方を読むと", "2 つの断片を読むと"))
    assert t is None and note == "メタの語", note
    t, note, odd = J.check_output(C, path, good.replace("両方を読むと", "両规定を読むと"))
    assert t is None and note == "日本語に無い字" and odd == ["规"], (note, odd)
    cc = dict(path, type="cc")
    t, note, _ = J.check_output(C, cc, good.split("\n\n問")[0])
    assert t is not None, note
    raw = "===== h1-000001|cot\n本文 1\n===== cc-h1-s000-0001|cc\n本文 2\n"
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "x.txt"; f.write_text(raw, encoding="utf-8")
        assert J.parse_out(f) == {"h1-000001|cot": "本文 1", "cc-h1-s000-0001|cc": "本文 2"}
    return True


if __name__ == "__main__":
    n = 0
    for fn in (test_norm_and_keep, test_graph_and_traverse, test_cross_doc_any, test_secondary_sampling,
               test_ref_paths, test_cli_paths_select, test_holdout_list_readers, test_cli_docs_exclude_checks,
               test_build_default_unchanged, test_build_skip_chunks, test_collect_rows,
               test_dummy_scorers_read_holdout_with_corpus_ids, test_jobs_and_check):
        r = fn(); n += 1
        print(f"OK {fn.__name__}" + ("" if r is not False else " (一部を飛ばした)"))
    print(f"{n} 件の試験が通った")
