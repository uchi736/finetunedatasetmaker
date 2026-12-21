#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の部品の試験 (架空の小さなコーパスで動かす。LLM・埋め込みの窓口は使わない) (2026-12-18)。

  python3 scripts/augment/test_sog.py      # グラフ・探索・二次抽出・参照の経路 (numpy だけで動く)
  docker run ... cpt-pipeline-augment:dev python3 scripts/augment/test_sog.py   # 生成の仕事の作成と回収の検査も行う
"""
from __future__ import annotations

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
    good = ("SDB-A001 は給水ポンプの余裕率を SDB-B002 の 2 に委ねている。SDB-B002 では給水ポンプの余裕率を 12.5 % と定めており、"
            "両方を読むと余裕率の値が決まる。\n\n問: 給水ポンプの余裕率はいくつか。\n推論:\n1. SDB-A001 は SDB-B002 の 2 による。\n"
            "2. SDB-B002 は 12.5 % と定める。\n答え: 12.5 % である。")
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
               test_ref_paths, test_cli_paths_select, test_jobs_and_check):
        r = fn(); n += 1
        print(f"OK {fn.__name__}" + ("" if r is not False else " (一部を飛ばした)"))
    print(f"{n} 件の試験が通った")
