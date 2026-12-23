#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_training_corpus.py と fetch_replay.py の試験 (架空の小さなデータで動かす)。
  python3 scripts/corpus/test_corpus_build.py          # 追加のライブラリなしで動く。datasets があれば読み出しの試験も行う
"""
import hashlib, json, os, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
PY = sys.executable
BUILD = str(HERE / "build_training_corpus.py"); FETCH = str(HERE / "fetch_replay.py")


def w(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sent(tag, i, n=200):
    base = f"架空の規定 {tag} の第 {i} 項である。" 
    return (base + "設計圧力と設計温度を定め、材料と肉厚を決める手順を示す。" * 20)[:n] + f"[{tag}-{i}]"


def fixture(d: Path, aug_per_chunk=30, replay_n=400):
    main = [{"text": sent("M", i), "doc": f"DS-{i // 5:02d}", "src_key": f"m{i}"} for i in range(40)]
    main[3]["text"] = main[2]["text"]                                   # 重複 1 件
    spa = [{"text": sent(f"Mspa{k}", i), "doc": f"DS-{i // 5:02d}", "src_key": f"m{i}", "kind": "spa"} for i in range(40) for k in range(aug_per_chunk)]
    sog = [{"text": sent(f"Msog{k}", i), "doc": f"DS-{i // 5:02d}", "src_key": f"m{i}", "kind": "sog"} for i in range(40) for k in range(6)]
    adj = [{"text": sent("A", i, 260), "doc": f"TR-{i}", "rights": ("third_party" if i % 4 == 0 else "own")} for i in range(300)]
    adja = [{"text": sent(f"Aspa{k}", i, 260), "doc": f"TR-{i}", "src_key": f"a{i}", "rights": "own"} for i in range(300) if i % 4 for k in range(8)]
    rep = [{"text": sent("R", i, 300), "kind": "replay"} for i in range(replay_n)]
    for name, rows in (("main", main), ("spa", spa), ("sog", sog), ("adj", adj), ("adja", adja), ("rep", rep)):
        w(d / f"{name}.jsonl", rows)
    (d / "holdout.txt").write_text("DS-07\n", encoding="utf-8")
    cfg = dict(name="t", total_tokens=400_000, seed=7, min_chars=20, tokenizer={"ratio": 0.5},
               pack=dict(enabled=True, max_seq_len=512, separator="\n\n"), exclude_docs_files=[str(d / "holdout.txt")],
               layers=dict(
                   main=dict(budget={"multiplier_of_original": 20}, original=[{"path": str(d / "main.jsonl")}],
                             augmented=[{"path": str(d / "spa.jsonl"), "kind": "spa"}, {"path": str(d / "sog.jsonl"), "kind": "sog"}],
                             kind_share={"spa": 0.9, "sog": 0.1}),
                   replay=dict(budget={"share": 0.10}, original=[{"path": str(d / "rep.jsonl")}]),
                   adjacent=dict(budget={"remainder": True}, original=[{"path": str(d / "adj.jsonl"), "where": {"rights": ["public", "own"]}}],
                                 augmented=[{"path": str(d / "adja.jsonl"), "kind": "spa"}])))
    (d / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return cfg


def run(*args, ok=True):
    p = subprocess.run([PY, *args], capture_output=True, text=True)
    if ok and p.returncode != 0:
        raise AssertionError(p.stdout + p.stderr)
    return p


def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def test_build(d: Path):
    fixture(d)
    out = d / "out"
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json")); sel = man["selection"]
    main = rows(out / "by_layer" / "main.jsonl"); adj = rows(out / "by_layer" / "adjacent.jsonl"); rep = rows(out / "by_layer" / "replay.jsonl")
    # 取り置きの文書 DS-07 は原文も拡張も入らない。重複 1 件は落ちる
    assert not any(r["doc"] == "DS-07" for r in main), "取り置きが入っている"
    assert sel["main"]["excluded_by_holdout"] == 5 + 5 * 30 + 5 * 6
    orig = [r for r in main if r["role"] == "original"]
    assert len(orig) == 35 - 1, len(orig)
    # 量: 主 = 原文の 20 倍、リプレイ = 全体の 10%、隣接 = 残り
    o_tok = sum(r["n"] for r in orig)
    assert abs(sel["main"]["budget"] - o_tok * 20) <= 20 * 110, (sel["main"]["budget"], o_tok)   # 重複を落とす前の原文で決まる
    assert sel["replay"]["budget"] == 40_000
    assert sel["adjacent"]["budget"] == 400_000 - sel["main"]["budget"] - 40_000
    for name in ("main", "replay"):
        assert sel[name]["used"] <= sel[name]["budget"] + 200 and sel[name]["shortfall"] <= 200, (name, sel[name])
    # 拡張は元のチャンクごとに均等、種類の割合はおよそ 9:1
    aug = [r for r in main if r["role"] == "augmented"]
    kinds = Counter(r["kind"] for r in aug); assert 0.84 < kinds["spa"] / len(aug) < 0.94, kinds
    per = Counter(r["text"].rsplit("-", 1)[1] for r in aug if r["kind"] == "spa")
    assert max(per.values()) - min(per.values()) <= 1, (max(per.values()), min(per.values()))
    # 権利の条件: 他社の文書は隣接に入らない
    assert all("TR-" in r["doc"] and int(r["doc"][3:]) % 4 for r in adj)
    assert man["rights"]["adjacent"].get("third_party") is None
    # 詰め込み: 系列長以下、層を混ぜない、選んだ文章がすべて入る
    tr = rows(out / "train.jsonl")
    assert all(x["n_tokens"] <= 512 for x in tr)
    assert Counter(x["layer"] for x in tr).keys() == {"main", "adjacent", "replay"}
    joined = "\n\n".join(x["text"] for x in tr)
    assert all(r["text"] in joined for r in main[:50] + rep[:50])
    assert sum(x["n_pieces"] for x in tr) == len(main) + len(adj) + len(rep)
    # 再現性: 同じ設定なら同じ出力
    out2 = d / "out2"; run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out2), "--allow-short")
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h(out / "train.jsonl") == h(out2 / "train.jsonl")
    return man


def test_split_long(d: Path):
    """系列長を超える長い文章は、切れ目で分けて全部入る (切り捨てない)"""
    cfg = fixture(d)
    longs = [{"text": "\n".join(f"長い文章 {i} の第 {k} 段落である。" + "一般の話題を述べる。" * 12 for k in range(30)), "kind": "replay"} for i in range(5)]
    w(d / "rep.jsonl", longs + [{"text": sent("R", i, 300), "kind": "replay"} for i in range(200)])
    out = d / "o"
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json")); tr = rows(out / "train.jsonl")
    assert man["layers"]["replay"]["long_texts_split"] == 5 and man["layers"]["replay"]["over_max_len"] == 0
    assert all(x["n_tokens"] <= 512 for x in tr)
    joined = "\n".join(x["text"] for x in tr if x["layer"] == "replay")
    assert all(f"長い文章 {i} の第 {k} 段落である。" in joined for i in range(5) for k in range(30)), "分けたときに落ちた段落がある"


def test_doc_order(d: Path):
    """原文は文書の順のまま詰まる: 1 つの系列の中で、同じ文書のチャンクは元の順で隣り合う"""
    fixture(d)
    docs = [{"text": f"[DOC-{k:02d} > 第 {i} 節]\n" + "この節の本文である。" * 14, "doc": f"DOC-{k:02d}"} for k in range(12) for i in range(9)]
    w(d / "main.jsonl", docs)
    out = d / "o"
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    import re
    seen = {}
    n_multi = 0
    for x in rows(out / "train.jsonl"):
        if x["layer"] != "main" or x["kinds"] != ["original"]:
            continue
        ids = [(m.group(1), int(m.group(2))) for m in re.finditer(r"\[(DOC-\d+) > 第 (\d+) 節\]", x["text"])]
        n_multi += len(ids) > 1
        for (d1, i1), (d2, i2) in zip(ids, ids[1:]):
            assert (d1 == d2 and i2 == i1 + 1) or (d1 != d2 and i2 == 0), f"順が崩れている: {ids}"
        for k, i in ids:
            seen.setdefault(k, []).append(i)
    assert n_multi > 5 and all(sorted(v) == list(range(9)) for v in seen.values()) and len(seen) == 12, seen


def test_short(d: Path):
    fixture(d, aug_per_chunk=2)
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "o"), ok=False)
    assert p.returncode != 0 and "量が足りない" in (p.stdout + p.stderr) and not (d / "o" / "train.jsonl").exists()
    p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"), "--json", str(d / "plan.json"))
    plan = json.load(open(d / "plan.json"))
    assert "main" in plan["info"]["short_layers"] and plan["report"]["main"]["need_augmented_per_chunk"] > 0
    assert "拡張があと" in p.stdout


def test_assumed_original(d: Path):
    """主の原文がまだ無いときも、想定の量で計画を立てられる"""
    cfg = fixture(d)
    cfg["layers"]["main"] = dict(budget={"multiplier_of_original": 20, "assume_original_tokens": 5000},
                                 original=[{"path": str(d / "nai.jsonl")}], augmented=[{"path": str(d / "nai2.jsonl")}])
    (d / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"), "--json", str(d / "plan.json"))
    plan = json.load(open(d / "plan.json"))
    assert plan["report"]["main"]["budget"] == 100_000 and plan["report"]["adjacent"]["budget"] == 400_000 - 100_000 - 40_000
    assert "原文がまだ無い" in p.stdout


def test_missing_input(d: Path):
    cfg = fixture(d)
    cfg["layers"]["replay"]["original"] = [{"path": str(d / "nai" / "*.jsonl")}]
    (d / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"))
    assert "入力が見つからない" in p.stdout


def test_fetch(d: Path):
    try:
        import datasets  # noqa: F401
    except ImportError:
        print("  (datasets が無いので読み出しの試験は飛ばす)"); return False
    w(d / "src_text.jsonl", [{"text": sent("W", i, 400), "lang": ("ja" if i % 2 else "en")} for i in range(3000)])
    w(d / "src_chat.jsonl", [{"messages": [{"role": "user", "content": f"質問 {i} " + "あ" * 150}, {"role": "assistant", "content": f"回答 {i} " + "い" * 150}]} for i in range(2000)])
    cfg = dict(name="r", out_dir=str(d / "cache"), total_tokens=60_000, seed=3, tokenizer={"ratio": 0.5},
               sources=[dict(name="text", dataset="json", data_files=str(d / "src_text.jsonl"), share=0.75, text_field="text", where={"lang": "ja"}, shuffle_buffer=500, min_chars=50),
                        dict(name="chat", dataset="json", data_files=str(d / "src_chat.jsonl"), share=0.25, messages_field="messages", shuffle_buffer=500, min_chars=50)])
    (d / "r.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    run(FETCH, "fetch", "--config", str(d / "r.yaml"))
    man = json.load(open(d / "cache" / "manifest.json")); s = {x["name"]: x for x in man["sources"]}
    assert 45_000 <= s["text"]["tokens"] <= 45_300 and 15_000 <= s["chat"]["tokens"] <= 15_300, s
    assert s["text"]["read"] < 3000, "必要な量で止まっていない"
    t = rows(d / "cache" / "text.jsonl"); c = rows(d / "cache" / "chat.jsonl")
    ids = [int(r["text"].rsplit("-", 1)[1].rstrip("]")) for r in t]
    assert all(i % 2 for i in ids), "条件 (lang=ja) が効いていない"
    assert ids != sorted(ids), "読みながら混ぜていない"
    assert c[0]["text"].startswith("質問: ") and "\n回答: " in c[0]["text"]
    return True


def test_holdout_file_required(d: Path):
    """明示した除外一覧が無効なときは、量の不足を許した場合でも書き出さない。"""
    fixture(d)
    held, out = d / "holdout.txt", d / "out"
    held.unlink()
    for data in (None, b"", b"  # comment\n\n", b"\xff"):
        if data is not None:
            held.write_bytes(data)
        p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short", ok=False)
        assert p.returncode and "holdout.txt" in p.stderr and not out.exists(), (data, p.stderr)
        p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"), "--json", str(d / "plan.json"))      # 計画は警告を出して続ける
        warn = json.load(open(d / "plan.json"))["info"]["holdout_warnings"]
        assert len(warn) == 1 and "holdout.txt" in warn[0] and "除外せずに計算した" in p.stdout, (data, p.stdout)


def test_multi_doc_holdout(d: Path):
    """複数の文書から作った拡張 (SoG) は、元の文書のどれか 1 つでも取り置きなら外す (2026-12-18)。"""
    fixture(d)
    (d / "holdout.txt").write_text("DS-07\n", encoding="utf-8-sig")
    sog = rows(d / "sog.jsonl")
    sog.append({"text": sent("Mcross", 0), "doc": "DS-00", "docs": ["DS-00", "DS-07"], "src_key": "sog:x", "kind": "sog"})
    sog.append({"text": sent("Mcross", 1), "doc": "DS-00", "docs": ["DS-00", "DS-01"], "src_key": "sog:y", "kind": "sog"})
    w(d / "sog.jsonl", sog)
    out = d / "out"
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    sel = json.load(open(out / "manifest.json"))["selection"]
    assert sel["main"]["excluded_by_holdout"] == 5 + 5 * 30 + 5 * 6 + 1, sel["main"]["excluded_by_holdout"]
    texts = {r["text"] for r in rows(out / "by_layer" / "main.jsonl")}
    assert sent("Mcross", 0) not in texts, "取り置きの文書をまたぐ拡張が入っている"
    return True


if __name__ == "__main__":
    n = 0
    for fn in (test_build, test_holdout_file_required, test_multi_doc_holdout, test_split_long, test_doc_order, test_short, test_assumed_original, test_missing_input, test_fetch):
        with tempfile.TemporaryDirectory() as td:
            r = fn(Path(td)); n += 1
            print(f"OK {fn.__name__}" + ("" if r is not False else " (一部を飛ばした)"))
    print(f"{n} 件の試験が通った")
