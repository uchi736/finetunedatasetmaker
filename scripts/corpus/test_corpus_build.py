#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_training_corpus.py と fetch_replay.py の試験 (架空の小さなデータで動かす)。
  python3 scripts/corpus/test_corpus_build.py          # PyYAML だけで動く。datasets があれば読み出しの試験も行う
  python3 scripts/corpus/test_corpus_build.py test_eval_chunks   # 名前を指定して一部だけ
  docker run --rm --memory=2g --memory-swap=2g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" \\
      cpt-pipeline-corpus:dev python3 scripts/corpus/test_corpus_build.py   # 全部 (datasets・tokenizers の入ったイメージ)
datasets が入っているのに読み込めない環境 (依存の版が合わない) では、読み出しの試験を飛ばさずに失敗させる。
"""
import hashlib, importlib, importlib.util, json, os, re, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable
BUILD = str(HERE / "build_training_corpus.py"); FETCH = str(HERE / "fetch_replay.py")
sys.path.insert(0, str(HERE))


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


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(d: Path, cfg: dict, name: str = "cfg.yaml") -> str:
    (d / name).write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(d / name)


def need_module(name: str) -> bool:
    """試験に要るモジュールがあるか。入っていなければ False (その試験を飛ばす)。入っているのに読み込めないときは、
    理由を隠さずに失敗させる (壊れた環境を「無い」として飛ばさない)"""
    if importlib.util.find_spec(name) is None:
        return False
    importlib.import_module(name)
    return True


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
    cfg = fixture(d)
    docs = [{"text": f"[DOC-{k:02d} > 第 {i} 節]\n" + "この節の本文である。" * 14, "doc": f"DOC-{k:02d}"} for k in range(12) for i in range(9)]
    w(d / "main.jsonl", docs)
    # 主の原文を差し替えたので、除外一覧の DS-07 はコーパスに無い (一致しない一覧は build を止める)。この試験では一覧を使わない
    cfg.pop("exclude_docs_files")
    (d / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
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
    if not need_module("datasets"):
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


# ---------------------------------------------------------------- 2026-12-23 の点検で足した試験
PER_DOC = 5 + 5 * 30 + 5 * 6          # fixture の 1 文書あたりの行 (原文 5・SPA 150・SoG 30)


def test_holdout_ids(d: Path):
    """除外一覧の文書 ID をコーパスと照らす。1 つも一致しない一覧があれば build は止まり (plan は警告)、一部だけ一致しないときは
    警告して manifest に残す。空白区切り・行末の注記・BOM・注記の行は holdout.read_doc_list の書き方で読む"""
    cfg = fixture(d)
    held = d / "holdout.txt"
    for k, (data, n_docs) in enumerate((("DS-07 DS-01\n", 2), ("DS-07  # 評価用\n", 1), ("\ufeff# 評価用の文書\nDS-07、DS-02\n", 2))):
        held.write_text(data, encoding="utf-8")
        o = d / f"ok{k}"
        run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(o), "--allow-short")
        sel = json.load(open(o / "manifest.json"))["selection"]
        assert sel["main"]["excluded_by_holdout"] == PER_DOC * n_docs, (data, sel["main"]["excluded_by_holdout"])
        assert not any(r["doc"] == "DS-07" for r in rows(o / "by_layer" / "main.jsonl")), data
    out = d / "out"
    for data in ("DS-7\n", "DS-07.md\n", "DS－07\n"):          # 表記の揺れ・拡張子・全角のハイフン: 1 つも一致しない
        held.write_text(data, encoding="utf-8")
        p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short", ok=False)
        assert p.returncode and "1 つもコーパスに無い" in p.stderr and "holdout.txt" in p.stderr and not out.exists(), (data, p.stderr)
        p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"), "--json", str(d / "plan.json"))
        info = json.load(open(d / "plan.json"))["info"]
        assert len(info["holdout_warnings"]) == 1 and "1 つもコーパスに無い" in p.stdout and "build では停止する" in p.stdout, p.stdout
        assert info["holdout"]["files"][0]["matched"] == 0 and info["holdout"]["files"][0]["unknown"] == [data.strip()]
    held.write_text("DS-07\nDS-99\n", encoding="utf-8")         # 一部だけ一致しない: 警告して続け、manifest に残す
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json"))
    hf = man["holdout"]["files"][0]
    assert (hf["ids"], hf["matched"], hf["unknown"], hf["sha256"]) == (2, 1, ["DS-99"], sha(held)), hf
    assert man["selection"]["main"]["excluded_by_holdout"] == PER_DOC
    assert "コーパスに無い (DS-99)" in p.stdout and any("DS-99" in x for x in man["warnings"]), p.stdout
    # 設定に直接書く exclude_docs: 文字列は止める。一覧でも 1 つも一致しなければ止める。一致すれば一覧のファイルと合わせて外す
    for k, (v, msg) in enumerate((("DS-07", "文字列の一覧"), (["DS-99"], "1 つもコーパスに無い"))):
        path = save(d, dict(cfg, exclude_docs=v), f"inline{k}.yaml")
        p = run(BUILD, "build", "--config", path, "--out", str(d / "o_inline"), "--allow-short", ok=False)
        assert p.returncode and msg in p.stderr and not (d / "o_inline").exists(), (v, p.stderr)
    held.write_text("DS-07\n", encoding="utf-8")
    run(BUILD, "build", "--config", save(d, dict(cfg, exclude_docs=["DS-01"]), "inline.yaml"), "--out", str(d / "o_inline"), "--allow-short")
    man = json.load(open(d / "o_inline" / "manifest.json"))
    assert man["selection"]["main"]["excluded_by_holdout"] == PER_DOC * 2 and man["holdout"]["inline"] == dict(ids=1, matched=1, unknown=[])
    assert man["holdout"]["docs_matched"] == 2


def test_config_keys(d: Path):
    """設定の鍵の綴りの誤りは build を止める (plan は警告して続ける)。綴りの近い鍵を示す。量を計算できない形は plan も止まる"""
    cfg = fixture(d)

    def variant(edit):
        c = json.loads(json.dumps(cfg)); edit(c); return c
    cases = [(variant(lambda c: c.__setitem__("exclude_doc_files", c.pop("exclude_docs_files"))), "設定の鍵 exclude_doc_files は使えない。exclude_docs_files の誤りか"),
             (variant(lambda c: c.__setitem__("exclude_chunk_files", ["eval.jsonl"])), "設定の鍵 exclude_chunk_files は使えない。exclude_chunks_files の誤りか"),
             (variant(lambda c: c["layers"]["main"].__setitem__("kind_shares", c["layers"]["main"].pop("kind_share"))), "layers.main の鍵 kind_shares は使えない。kind_share の誤りか"),
             (variant(lambda c: c["layers"]["main"]["augmented"][1].__setitem__("kinds", c["layers"]["main"]["augmented"][1].pop("kind"))), "layers.main.augmented[1] の鍵 kinds は使えない。kind の誤りか"),
             (variant(lambda c: c["pack"].__setitem__("max_seq_length", c["pack"].pop("max_seq_len"))), "pack の鍵 max_seq_length は使えない。max_seq_len の誤りか"),
             (variant(lambda c: c["layers"]["replay"]["budget"].__setitem__("shares", 0.1)), "layers.replay.budget の鍵 shares は使えない。share の誤りか")]
    for k, (c, msg) in enumerate(cases):
        path = save(d, c, f"c{k}.yaml")
        p = run(BUILD, "build", "--config", path, "--out", str(d / "o"), "--allow-short", ok=False)
        assert p.returncode and msg in p.stderr and "書き出していない" in p.stderr and not (d / "o").exists(), (msg, p.stderr)
        p = run(BUILD, "plan", "--config", path, "--json", str(d / "plan.json"))
        probs = json.load(open(d / "plan.json"))["info"]["config_problems"]
        assert len(probs) == 1 and msg in probs[0] and "この設定のまま計算した (build では停止する)。" in p.stdout, (msg, probs)
    for edit, msg in ((lambda c: c["layers"]["replay"].__setitem__("original", [{"pth": "x.jsonl"}]), "path (入力のファイル) が無い"),
                      (lambda c: c["layers"]["main"].__setitem__("kind_share", {"spa": 0}), "割合の合計が 0 である")):
        p = run(BUILD, "plan", "--config", save(d, variant(edit), "fatal.yaml"), ok=False)
        assert p.returncode and msg in p.stderr, p.stderr


def test_eval_chunks(d: Path):
    """評価用のチャンク (exclude_chunks_files) と本文が重なる原文・拡張と、重なる原文から作った拡張は入らない。
    分割が違うため評価用の本文が大きいチャンクの一部に入った場合 (チャンクの側から見ると半分未満) も外す"""
    sys.path.insert(0, str(HERE.parent / "augment"))
    import holdout as H
    cfg = fixture(d)
    ev = ["".join(f"項目{j:03d}は試験の値{j * 7:04d}を用いる。" for j in range(k * 30, k * 30 + 30)) for k in range(2)]
    w(d / "eval.jsonl", [{"text": t} for t in ev])
    adj = rows(d / "adj.jsonl")
    adj[1]["text"] = "[TR-1 > 第 1 節]\n" + ev[0]                                                # 全部が評価用の本文
    adj[2]["text"] = "[TR-2 > 第 2 節]\n" + sent("A", 2, 260) + ev[1][:120] + sent("A", 2, 200)     # 一部 (120 字) だけ
    adj[3]["text"] = "[TR-3 > 第 3 節]\n" + sent("A", 3, 260) + ev[0][40:70] + sent("A", 3, 200)    # 30 字の共通部分だけ: 残す
    adj[4]["text"] = "[TR-4 > 第 4 節]\n" + ev[1]           # 他社の文書 (where で読まない行)。そこから作った拡張は外す
    # 40 字ごとに 1 字違う写し (続けて同じ部分は 50 字未満、チャンクの側から見ても半分未満): 評価用のチャンクの 3 割以上を含むので外す
    adj[6]["text"] = "[TR-6 > 第 6 節]\n" + sent("A", 6, 260) + "※".join(ev[1][k:k + 40] for k in range(0, len(ev[1]), 40)) + sent("A", 6, 260)
    w(d / "adj.jsonl", adj)
    extra = [{"text": sent("Aev0", 1, 260), "doc": "TR-1", "kind": "spa", "corpus": "adj.jsonl", "src_idx": 1, "rights": "own"},
             {"text": sent("Aev1", 5, 260), "doc": "TR-5", "kind": "spa", "corpus": "adj.jsonl", "src_idx": 5, "rights": "own"},
             {"text": sent("Aev2", 7, 200) + ev[1][:100], "doc": "TR-7", "kind": "spa", "rights": "own"},
             {"text": sent("Aev3", 9, 260), "doc": "TR-9", "kind": "spa", "corpus": "nai.jsonl", "src_idx": 1, "rights": "own"},
             {"text": sent("Aev4", 10, 260), "doc": "TR-10", "docs": ["TR-10", "TR-2"], "kind": "sog_cot", "src_key": "sog:z",
              "corpus": "adj.jsonl", "src_idxs": [10, 2], "rights": "own"},
             {"text": sent("Aev5", 4, 260), "doc": "TR-4", "kind": "spa", "corpus": "adj.jsonl", "src_idx": 4, "rights": "own"}]
    w(d / "adja.jsonl", rows(d / "adja.jsonl") + extra)
    main = rows(d / "main.jsonl")
    main[10]["text"] = "[DS-02 > 第 1 節]\n" + ev[0]       # 主の原文 (src_key m10)。同じ src_key の SPA 30 本・SoG 6 本も外す
    w(d / "main.jsonl", main)
    cfg["exclude_chunks_files"] = [str(d / "eval.jsonl")]
    out = d / "out"
    p = run(BUILD, "build", "--config", save(d, cfg), "--out", str(out), "--allow-short")
    assert "評価用のチャンクの除外: eval.jsonl (2 件)" in p.stdout and "評価用のチャンクとの重なりで除外 7 件 (原文 3・拡張 4)" in p.stdout, p.stdout
    man = json.load(open(out / "manifest.json"))
    ec, sel = man["exclude_chunks"], man["selection"]
    assert ec["files"] == [dict(path=os.path.normpath(str(d / "eval.jsonl")), sha256=sha(d / "eval.jsonl"), rows=2)], ec
    assert ec["rule"] == dict(min_share=0.5, min_span=50, min_contain=0.3) and ec["eval_hit"] == 2, ec
    assert ec["excluded"] == dict(main=37, replay=0, adjacent=7), ec["excluded"]
    assert sel["adjacent"]["eval_chunks"] == dict(original=3, augmented=1, augmented_from_original=3,
                                                  augmented_source_unknown=sum(1 for i in range(300) if i % 4) * 8 + 1), sel["adjacent"]
    assert sel["main"]["eval_chunks"] == dict(original=1, augmented=0, augmented_from_original=36, augmented_source_unknown=0)
    assert sel["main"]["excluded_by_holdout"] == PER_DOC and sel["adjacent"]["excluded_by_eval_chunks"] == 7
    texts = {r["text"] for r in rows(out / "by_layer" / "adjacent.jsonl")}
    piece = ev[1][:40]                                     # adj[6] の写しの先頭 (adj[6] は系列長を超えるので分けて入る)
    assert not {adj[1]["text"], adj[2]["text"]} & texts and not any(piece in t for t in texts) and adj[3]["text"] in texts
    assert not {extra[k]["text"] for k in (0, 2, 4, 5)} & texts and {extra[1]["text"], extra[3]["text"]} <= texts
    assert not any(r["text"].endswith("-10]") for r in rows(out / "by_layer" / "main.jsonl")), "外した原文から作った拡張が入っている"
    assert H.overlap([x["text"] for x in rows(out / "train.jsonl")], ev) == {}, "学習データに評価用のチャンクと重なる系列がある"
    # 判定は設定で変えられる: 評価用のチャンクの側の割合を使わないと、写し (adj[6]) は残る
    run(BUILD, "build", "--config", save(d, dict(cfg, exclude_chunks_min_contain=None)), "--out", str(d / "o_nc"), "--allow-short")
    sel = json.load(open(d / "o_nc" / "manifest.json"))["selection"]
    assert sel["adjacent"]["eval_chunks"]["original"] == 2 and any(piece in r["text"] for r in rows(d / "o_nc" / "by_layer" / "adjacent.jsonl"))
    p = run(BUILD, "build", "--config", save(d, dict(cfg, exclude_chunks_min_span=10)), "--out", str(d / "o2"), "--allow-short", ok=False)
    assert p.returncode and "判定の設定が正しくない" in p.stderr and not (d / "o2").exists(), p.stderr
    for v in (True, "0.5"):                            # 数でない値 (true・文字列) も止める
        p = run(BUILD, "build", "--config", save(d, dict(cfg, exclude_chunks_min_share=v)), "--out", str(d / "o2"), "--allow-short", ok=False)
        assert p.returncode and "exclude_chunks_min_share) は数で書く" in p.stderr and not (d / "o2").exists(), (v, p.stderr)
    # 指定したファイルが無い・本文が無い・短すぎて照らせないときは、build は書き出さず、plan は警告して続ける
    save(d, cfg)
    for data in (None, b"", b'{"id": 1}\n', '{"text": "短い本文"}\n'.encode("utf-8")):
        (d / "eval.jsonl").unlink(missing_ok=True)
        if data is not None:
            (d / "eval.jsonl").write_bytes(data)
        p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "o2"), "--allow-short", ok=False)
        assert p.returncode and "eval.jsonl" in p.stderr and not (d / "o2").exists(), (data, p.stderr)
        p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"), "--json", str(d / "plan.json"))
        info = json.load(open(d / "plan.json"))["info"]
        assert len(info["eval_problems"]) == 1 and info["exclude_chunks"] is None and "除外をせずに計算した" in p.stdout, (data, p.stdout)
    cfg.pop("exclude_chunks_files")                    # 指定が無いときは「なし」と表示する
    p = run(BUILD, "plan", "--config", save(d, cfg), "--json", str(d / "plan.json"))
    assert "評価用のチャンクの除外: なし" in p.stdout and json.load(open(d / "plan.json"))["info"]["exclude_chunks"] is None


def test_eval_questions(d: Path):
    """問いの行 (「問:」「Q:」) が評価の設問と似た文章は入らない (原文も拡張も)。設問の根拠と同じ組の SoG であることだけでは外さない"""
    cfg = fixture(d)
    w(d / "q.jsonl", [{"question": "架空の規定 DS-03 で設計圧力の上限を定める部門はどこか。"}, {"text": "問: 第 9 項の肉厚の決め方は何か。"}])
    qa = {"text": sent("Qa", 15) + "\n問: 架空の規定 DS-03 で設計圧力の上限を定める部門はどこか。\n答: 設計部である。", "doc": "DS-03", "src_key": "m15", "kind": "spa"}
    qb = {"text": sent("Qb", 16) + "\n問：架空の規定ＤＳ－03で、設計圧力の上限を定める部門はどこか\n答: 設計部である。", "doc": "DS-03", "src_key": "m16", "kind": "spa"}
    qc = {"text": sent("Qc", 17) + "\n問: 架空の規定 DS-03 の設計温度の下限はいくらか。\n答: 0 度である。", "doc": "DS-03", "src_key": "m17", "kind": "spa"}
    qe = {"text": sent("Qe", 18) + "\n設例: 架空の規定 DS-03 で設計圧力の上限を定める部門はどこか。これは設計部である。", "doc": "DS-03", "src_key": "m18", "kind": "spa"}
    qd = {"text": sent("Qd", 19) + "\n問: DS-03 と DS-01 のどちらを先に改訂したか。\n答: DS-01 である。", "doc": "DS-03", "docs": ["DS-03", "DS-01"],
          "src_key": "sog:q", "kind": "sog"}
    w(d / "spa.jsonl", rows(d / "spa.jsonl") + [qa, qb, qc, qe])
    w(d / "sog.jsonl", rows(d / "sog.jsonl") + [qd])
    main = rows(d / "main.jsonl")
    main[20]["text"] += "\nQ: 第 9 項の肉厚の決め方は何か"
    w(d / "main.jsonl", main)
    cfg["exclude_eval_questions_files"] = [str(d / "q.jsonl")]
    cfg["layers"]["main"]["budget"] = {"multiplier_of_original": 1000}    # 拡張を全部使う量にして、外したものだけが入らないことを見る
    out = d / "out"
    p = run(BUILD, "build", "--config", save(d, cfg), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json"))
    eq, sel = man["exclude_eval_questions"], man["selection"]["main"]
    assert sel["eval_questions"] == dict(original=1, augmented=2) and sel["excluded_by_eval_questions"] == 3, sel
    assert eq["files"] == [dict(path=os.path.normpath(str(d / "q.jsonl")), sha256=sha(d / "q.jsonl"), rows=2)], eq
    assert (eq["threshold"], eq["ngram"], eq["questions"], eq["eval_hit"], eq["question_lines"]) == (0.6, 3, 2, 2, 5), eq
    assert eq["excluded"] == dict(main=3, replay=0, adjacent=0) and eq["text_overlap"]["main"] == 1, eq
    texts = {r["text"] for r in rows(out / "by_layer" / "main.jsonl")}
    assert not {qa["text"], qb["text"], main[20]["text"]} & texts, "評価の設問と似た問いが入っている"
    assert {qc["text"], qd["text"], qe["text"]} <= texts, "似ていない問い・同じ組の SoG・問いの行の無い拡張まで外している"
    assert "評価の設問と似た問いで除外 3 件" in p.stdout and "似た問いのある設問 2 問" in p.stdout, p.stdout
    # 閾値は設定で変えられる (0.95 では、全角と句読点だけ違う問いと、句点の有無だけ違う問いは残る)
    run(BUILD, "build", "--config", save(d, dict(cfg, exclude_eval_questions_threshold=0.95)), "--out", str(d / "o95"), "--allow-short")
    assert json.load(open(d / "o95" / "manifest.json"))["selection"]["main"]["eval_questions"] == dict(original=0, augmented=1)
    for v in (1.5, True, "0.6"):                       # 範囲の外・数でない閾値は止める
        p = run(BUILD, "build", "--config", save(d, dict(cfg, exclude_eval_questions_threshold=v)), "--out", str(d / "o2"),
                "--allow-short", ok=False)
        assert p.returncode and "exclude_eval_questions_threshold" in p.stderr and not (d / "o2").exists(), (v, p.stderr)
    # 設問は holdout.load_eval_questions で読む (question、無ければ query、text)。query だけの行も設問として照らす
    w(d / "q.jsonl", [{"query": "架空の規定 DS-03 の設計温度の下限はいくらか。"}, {"id": 2}])
    run(BUILD, "build", "--config", save(d, cfg), "--out", str(d / "oq"), "--allow-short")
    man = json.load(open(d / "oq" / "manifest.json"))
    assert man["exclude_eval_questions"]["questions"] == 1 and man["selection"]["main"]["eval_questions"] == dict(original=0, augmented=1), man["selection"]["main"]
    assert qc["text"] not in {r["text"] for r in rows(d / "oq" / "by_layer" / "main.jsonl")}
    for data, msg in ((None, "を読み込めない (No such file or directory)。"), (b'{"id": 1}\n', "q.jsonl に設問 (question・query・text) がない。"),
                      (b'{"question": "a"}\n{"question": \n', "q.jsonl の 2 行目を JSON として読み込めない。")):
        (d / "q.jsonl").unlink(missing_ok=True)       # 無い・設問が無い・壊れた行があるときは、build は書き出さない
        if data is not None:
            (d / "q.jsonl").write_bytes(data)
        p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "o2"), "--allow-short", ok=False)
        assert p.returncode and "q.jsonl" in p.stderr and msg in p.stderr and not (d / "o2").exists(), (data, p.stderr)
    p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"), "--json", str(d / "plan.json"))
    assert len(json.load(open(d / "plan.json"))["info"]["eval_problems"]) == 1 and "除外をせずに計算した" in p.stdout


def test_kind_family(d: Path):
    """kind_share の種類は「_」の前の部分でも照らす (SoG の出力の kind sog_cot は sog に数える)。kind_share に無い種類は使わず、表示する"""
    cfg = fixture(d)
    w(d / "sog.jsonl", [dict(r, kind="sog_cot") for r in rows(d / "sog.jsonl")])
    w(d / "graph.jsonl", [{"text": sent("G", i), "doc": f"DS-{i // 5:02d}", "src_key": f"m{i}", "kind": "graph_rel"} for i in range(40)])
    cfg["layers"]["main"]["augmented"] = [{"path": str(d / "spa.jsonl"), "kind": "spa"}, {"path": str(d / "sog.jsonl")}, {"path": str(d / "graph.jsonl")}]
    out = d / "out"
    p = run(BUILD, "build", "--config", save(d, cfg), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json")); sel = man["selection"]["main"]
    kinds = Counter(r["kind"] for r in rows(out / "by_layer" / "main.jsonl"))
    assert kinds["sog_cot"] > 0 and "graph_rel" not in kinds and sel["by_kind"]["sog"]["used"] > 0, (kinds, sel["by_kind"])
    assert sel["unassigned_kinds"]["graph_rel"]["rows"] == 35 and sel["unassigned_kinds"]["graph_rel"]["tokens"] > 0, sel["unassigned_kinds"]
    assert "kind_share に無い種類の拡張 graph_rel (35 本) を使わない" in p.stdout and any("graph_rel" in x for x in man["warnings"])
    aug = [r for r in rows(out / "by_layer" / "main.jsonl") if r["role"] == "augmented"]
    assert 0.84 < sum(1 for r in aug if r["kind"] == "spa") / len(aug) < 0.94      # 割合は kind: sog と書いたときと同じ


def test_kind_share_fill(d: Path):
    """種類ごとの割当て・使用・不足を表に出す。kind_share_fill: true のときだけ、足りない種類の分をほかの種類で埋める。
    原文の無い層の不足は、1 チャンクあたりの本数ではなくトークン数で示す"""
    cfg = fixture(d)
    w(d / "sog.jsonl", [r for r in rows(d / "sog.jsonl") if r["text"].startswith("架空の規定 Msog0 ")])   # SoG は 1 チャンクに 1 本
    w(d / "x.jsonl", [{"text": sent("X", i), "doc": f"XS-{i}", "kind": "spa"} for i in range(10)])
    cfg["layers"]["extra"] = dict(budget={"tokens": 50_000}, augmented=[{"path": str(d / "x.jsonl"), "kind": "spa"}])
    p = run(BUILD, "plan", "--config", save(d, cfg), "--json", str(d / "plan.json"))
    plan = json.load(open(d / "plan.json")); r = plan["report"]["main"]; k = r["by_kind"]
    assert "main" in plan["info"]["short_layers"] and k["sog"]["quota"] > k["sog"]["used"] == k["sog"]["available"] and k["spa"]["used"] >= k["spa"]["quota"], k
    assert r["shortfall"] >= k["sog"]["quota"] - k["sog"]["used"] - 200 and "種類ごとの不足 sog 約" in p.stdout and "ほかの種類では埋めない" in p.stdout, p.stdout
    assert "原文が無いので、1 チャンクあたりの本数は出せない" in p.stdout and "約 0 本要る" not in p.stdout, p.stdout
    cfg["layers"]["main"]["kind_share_fill"] = True
    run(BUILD, "plan", "--config", save(d, cfg), "--json", str(d / "plan.json"))
    plan = json.load(open(d / "plan.json")); r = plan["report"]["main"]; k = r["by_kind"]
    assert "main" not in plan["info"]["short_layers"] and r["shortfall"] <= 200 and k["spa"]["filled"] > 0 and k["sog"]["filled"] == 0, r


def test_kind_share_zero(d: Path):
    """kind_share の割合 0 の種類は使わない (SoG を入れない対照の配合)。kind_share に無い種類の警告は出さず、kind_share_fill でも
    不足を埋めない。割合の合計が 0・負の割合・数でない割合は plan も止まる"""
    cfg = fixture(d)
    cfg["layers"]["main"]["kind_share"] = {"spa": 1.0, "sog": 0}
    out = d / "out"
    p = run(BUILD, "build", "--config", save(d, cfg), "--out", str(out), "--allow-short")
    sel = json.load(open(out / "manifest.json"))["selection"]["main"]
    kinds = Counter(r["kind"] for r in rows(out / "by_layer" / "main.jsonl"))
    assert kinds["sog"] == 0 and kinds["spa"] > 0, kinds
    k = sel["by_kind"]["sog"]
    assert (k["share"], k["quota"], k["used"], k["filled"]) == (0, 0, 0, 0) and k["available"] > 0, sel["by_kind"]
    assert sel["unassigned_kinds"] == {} and "kind_share に無い種類" not in p.stdout and "種類ごとの不足 sog" not in p.stdout, p.stdout
    # SPA が足りなくても、kind_share_fill: true で SoG を使わない
    w(d / "spa.jsonl", rows(d / "spa.jsonl")[:300])
    cfg["layers"]["main"]["kind_share_fill"] = True
    run(BUILD, "build", "--config", save(d, cfg), "--out", str(d / "o2"), "--allow-short")
    sel = json.load(open(d / "o2" / "manifest.json"))["selection"]["main"]
    assert sel["shortfall"] > 0 and sel["by_kind"]["sog"]["used"] == sel["by_kind"]["sog"]["filled"] == 0, sel["by_kind"]
    assert not any(r["kind"] == "sog" for r in rows(d / "o2" / "by_layer" / "main.jsonl"))
    for ks, msg in (({"spa": 0, "sog": 0.0}, "kind_share の割合の合計が 0 である"), ({"spa": 1.0, "sog": -0.1}, "「種類: 0 以上の割合」"),
                    ({"spa": "0.9"}, "「種類: 0 以上の割合」"), ({"spa": True}, "「種類: 0 以上の割合」"), ({}, "「種類: 0 以上の割合」")):
        cfg["layers"]["main"]["kind_share"] = ks
        p = run(BUILD, "plan", "--config", save(d, cfg, "bad.yaml"), ok=False)
        assert p.returncode and msg in p.stderr, (ks, p.stderr)


def test_sog_dedup(d: Path):
    """同じ組の SoG が複数の出力にあれば 1 つの出力の分だけを使う (全件の出力を優先。記録が無ければ設定で後に書いた出力)。
    1 つの出力の中の同じ組 (1 組に複数本) はそのまま使う。試作だけの出力と、記録と中身が違う出力は警告する。
    組は元のチャンク (src_idxs) と文書で照らす (抽出の回が違うと pid・src_key がずれる)。コーパスの版が異なる出力は別の組とする"""
    cfg = fixture(d)

    def sog_rows(tag, ps):
        return [{"text": sent(f"{tag}{n}", p), "kind": "sog_cot", "pid": f"h1_ref-{p:06d}", "key": f"h1_ref-{p:06d}|cot",
                 "src_key": f"sog:h1_ref-{p:06d}", "src_idxs": [p, p + 1], "docs": [f"DS-{p // 5:02d}", f"DS-{(p + 1) // 5:02d}"],
                 "doc": f"DS-{p // 5:02d}", "corpus": "main.jsonl", "made_by": "sog_pipeline"} for n, p in enumerate(ps)]
    w(d / "sog-trial.jsonl", sog_rows("Strial", [0, 1, 2]))
    w(d / "sog-full.jsonl", sog_rows("Sfull", list(range(10)) + [0]))      # 組 0 は 2 本 (同じ出力の中なので両方使う)

    def sidecar(name, complete, created, digest=None, corpus=None):
        rec = {"name": name, "created": created, "result": {"complete": complete},
               "output": {"file": f"{name}.jsonl", "sha256": digest or sha(d / f"{name}.jsonl")}}
        if corpus:                                                          # 生成に使ったコーパスの版
            rec["input"] = {"src": "main.jsonl", "sha256": corpus}
        (d / f"{name}.sog.json").write_text(json.dumps(rec), encoding="utf-8")
    sidecar("sog-trial", False, "2026-12-20T12:00:00", digest="0" * 64)
    sidecar("sog-full", True, "2026-12-22T09:00:00")
    aug = lambda *names: [{"path": str(d / "spa.jsonl"), "kind": "spa"}] + [{"path": str(d / f"{n}.jsonl"), "kind": "sog"} for n in names]
    cfg["layers"]["main"]["augmented"] = aug("sog-full", "sog-trial")       # 全件の出力を先に書いても、全件の出力を使う
    out = d / "out"
    p = run(BUILD, "build", "--config", save(d, cfg), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json"))
    texts = [r["text"] for r in rows(out / "by_layer" / "main.jsonl")]
    assert not any("Strial" in t for t in texts) and sum("Sfull" in t for t in texts) == 11, sum("Sfull" in t for t in texts)
    assert man["selection"]["main"]["sog_duplicates_dropped"] == 3
    assert man["sog_duplicates"] == [dict(kept=str(d / "sog-full.jsonl"), dropped=str(d / "sog-trial.jsonl"), rows=3)], man["sog_duplicates"]
    files = {f["file"]: f for f in man["input_files"]}
    assert files[str(d / "sog-trial.jsonl")]["sog"]["complete"] is False and files[str(d / "sog-full.jsonl")]["sog"]["sha256_match"] is True
    assert "sog-trial.jsonl は全件の出力ではない" in p.stdout and "記録と違う" in p.stdout, p.stdout
    for f in ("sog-trial", "sog-full"):                                     # 記録が無ければ、設定で後に書いた出力を使う
        (d / f"{f}.sog.json").unlink()
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "o2"), "--allow-short")
    man = json.load(open(d / "o2" / "manifest.json"))
    assert man["sog_duplicates"] == [dict(kept=str(d / "sog-trial.jsonl"), dropped=str(d / "sog-full.jsonl"), rows=4)], man["sog_duplicates"]

    # 抽出の回が違うと、同じ組でも番号 (pid・src_key) がずれる (評価用のチャンクで組を外した回など)。2026-12-23 の点検の例:
    # 試作の pid 5・6・7 と全件の pid 3・4・5 が、同じ組 (0,1)(1,2)(2,3) である
    def shifted(tag, pairs):                                                # pairs: [(pid の番号, 元のチャンク)]
        return [{"text": sent(f"{tag}{n}", s[0]), "kind": "sog_cot", "pid": f"h1_ref-{k:06d}", "key": f"h1_ref-{k:06d}|cot",
                 "src_key": f"sog:h1_ref-{k:06d}", "src_idxs": s, "docs": [f"DS-{s[0] // 5:02d}", f"DS-{s[1] // 5:02d}"],
                 "doc": f"DS-{s[0] // 5:02d}", "corpus": "main.jsonl", "made_by": "sog_pipeline"} for n, (k, s) in enumerate(pairs)]
    w(d / "sog-trial.jsonl", shifted("Ptrial", [(5, [0, 1]), (6, [1, 2]), (7, [2, 3])]))
    w(d / "sog-full.jsonl", shifted("Pfull", [(3, [0, 1]), (4, [1, 2]), (5, [2, 3]), (6, [3, 4])]))

    def build(tag, trial_corpus, full_corpus, trial_record=True):
        if trial_record:
            sidecar("sog-trial", False, "2026-12-20T12:00:00", corpus=trial_corpus)
        else:
            (d / "sog-trial.sog.json").unlink(missing_ok=True)
        sidecar("sog-full", True, "2026-12-22T09:00:00", corpus=full_corpus)
        o = d / tag
        p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(o), "--allow-short")
        texts = [r["text"] for r in rows(o / "by_layer" / "main.jsonl")]
        return p, json.load(open(o / "manifest.json")), sum("Ptrial" in t for t in texts), sum("Pfull" in t for t in texts)
    for tag, v1, v2 in (("o3", None, None), ("o4", "1" * 64, "1" * 64)):    # 記録が無い同士、同じ版: 全件の出力だけを使う
        p, man, n_trial, n_full = build(tag, v1, v2)
        assert (n_trial, n_full, man["selection"]["main"]["sog_duplicates_dropped"]) == (0, 4, 3), (tag, n_trial, n_full)
        assert man["sog_duplicates"] == [dict(kept=str(d / "sog-full.jsonl"), dropped=str(d / "sog-trial.jsonl"), rows=3)], man["sog_duplicates"]
        assert "コーパスの版" not in p.stdout, p.stdout
    assert {f["file"]: f["sog"]["corpus_sha256"] for f in man["input_files"] if "sog" in f} == \
        {str(d / "sog-full.jsonl"): "1" * 64, str(d / "sog-trial.jsonl"): "1" * 64}
    # コーパスの版が異なる・片方だけに記録がある: 番号が同じでも別のチャンクを指しうるので、両方を使って警告する
    msg = f"SoG の出力 {d / 'sog-full.jsonl'} と {d / 'sog-trial.jsonl'} に同じ組が 3 組あるが、コーパスの版"
    for tag, v1, v2, rec in (("o5", "1" * 64, "2" * 64, True), ("o6", None, "2" * 64, True), ("o7", None, "2" * 64, False)):
        p, man, n_trial, n_full = build(tag, v1, v2, rec)
        assert (n_trial, n_full, man["selection"]["main"]["sog_duplicates_dropped"], man["sog_duplicates"]) == (3, 4, 0, []), tag
        assert msg in p.stdout and sum(msg in x for x in man["warnings"]) == 1, (tag, p.stdout)
    # 元のチャンクの番号が同じでも、文書が違う行は別の組 (どちらの出力にも記録がない場合)
    w(d / "sog-trial.jsonl", [dict(r, docs=["DS-90", "DS-91"]) for r in shifted("Ptrial", [(5, [0, 1]), (6, [1, 2]), (7, [2, 3])])])
    for f in ("sog-trial", "sog-full"):
        (d / f"{f}.sog.json").unlink(missing_ok=True)
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "o7b"), "--allow-short")
    man = json.load(open(d / "o7b" / "manifest.json"))
    assert man["selection"]["main"]["sog_duplicates_dropped"] == 0 and man["sog_duplicates"] == [], man["sog_duplicates"]
    # 元のチャンク (src_idxs) の無い行は src_key で照らす
    nochunk = lambda tag: [{"text": sent(f"{tag}{k}", k), "kind": "sog", "src_key": f"sog:x{k}", "doc": "DS-01", "corpus": "main.jsonl"}
                           for k in range(2)]
    w(d / "sog-a.jsonl", nochunk("Na")); w(d / "sog-b.jsonl", nochunk("Nb"))
    cfg["layers"]["main"]["augmented"] = aug("sog-a", "sog-b")
    run(BUILD, "build", "--config", save(d, cfg), "--out", str(d / "o8"), "--allow-short")
    man = json.load(open(d / "o8" / "manifest.json"))
    assert man["sog_duplicates"] == [dict(kept=str(d / "sog-b.jsonl"), dropped=str(d / "sog-a.jsonl"), rows=2)], man["sog_duplicates"]


def test_manifest_provenance(d: Path):
    """manifest.json に、入力・除外一覧の sha256 と行数、文書 ID の一致の数、コードの版 (git が無い環境でも) を残す。by_layer に docs を書く"""
    fixture(d)
    w(d / "sog.jsonl", rows(d / "sog.jsonl") + [{"text": sent("Mcross", 1), "doc": "DS-00", "docs": ["DS-00", "DS-01"], "src_key": "sog:y", "kind": "sog"}])
    out = d / "out"
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json"))
    # 系列長・系列の n_tokens の最大・学習側の読み方 (false か rows。rows は EOS、事前学習版のトークナイザの false は BOS の分を足す)
    mx = max(x["n_tokens"] for x in rows(out / "train.jsonl"))
    pk = man["pack"]
    assert (pk["max_seq_len"], pk["max_tokens"], pk["keep_blank_lines"]) == (512, mx, False), pk
    assert pk["max_length_needed"] == dict(pack_false=mx, pack_false_bos=mx + 1, pack_rows=mx + 1), pk
    assert all(x in pk["trainer"] for x in ("data.pack: false か rows", "EOS", "BOS", "max_length_needed")), pk["trainer"]
    assert f"系列長 (pack.max_seq_len): 512 トークン。系列の n_tokens の最大: {mx:,} トークン (トークン数は見積りである)" in p.stdout, p.stdout
    assert (f"学習の設定: data.pack は false か rows (1 行を 1 サンプルとして読む)。data.max_length は、false では {mx:,} 以上 "
            f"(BOS を付ける事前学習版のトークナイザでは {mx + 1:,} 以上)、rows では EOS の分を足して {mx + 1:,} 以上にする。") in p.stdout, p.stdout
    files = {f["file"]: f for f in man["input_files"]}
    for name in ("main", "spa", "sog", "adj", "adja", "rep"):
        f = files[str(d / f"{name}.jsonl")]
        assert f["sha256"] == sha(d / f"{name}.jsonl") and f["rows"] == len(rows(d / f"{name}.jsonl")), f
    assert files[str(d / "adj.jsonl")]["loaded"] == 225                    # 他社の文書 75 行は where で読まない
    h = man["holdout"]["files"][0]
    assert (h["sha256"], h["ids"], h["matched"], h["unknown"]) == (sha(d / "holdout.txt"), 1, 1, []), h
    assert man["code_sha256"] == {"scripts/corpus/build_training_corpus.py": sha(BUILD),
                                  "scripts/augment/holdout.py": sha(HERE.parent / "augment" / "holdout.py")}
    if (ROOT / ".git").exists():                                           # 処理用のイメージには git が無い: .git を直接読む
        assert re.fullmatch(r"[0-9a-f]{40}", man["git_commit"] or ""), man["git_commit"]
    main = rows(out / "by_layer" / "main.jsonl")
    assert all("docs" in r for r in main) and any(r["docs"] == ["DS-00", "DS-01"] for r in main)
    assert man["pack"]["max_seq_len"] == 512 and 0 < man["pack"]["max_tokens"] <= 512 and "data.pack: false" in man["pack"]["trainer"]


def test_git_version(d: Path):
    """git が無い環境でも .git からコミットを読む (ブランチの参照・packed-refs・切り離した HEAD・worktree の .git ファイル)"""
    import build_training_corpus as B
    s1, s2 = "a" * 40, "b" * 40
    g = d / "r1" / ".git"; (g / "refs" / "heads").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n"); (g / "refs" / "heads" / "main").write_text(s1 + "\n")
    assert B.git_version(d / "r1") == (s1, "refs/heads/main")
    g = d / "r2" / ".git"; g.mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/work\n"); (g / "packed-refs").write_text(f"# pack-refs with: peeled\n{s1} refs/heads/x\n{s2} refs/heads/work\n")
    assert B.git_version(d / "r2") == (s2, "refs/heads/work")
    g = d / "r3" / ".git"; g.mkdir(parents=True); (g / "HEAD").write_text(s1 + "\n")
    assert B.git_version(d / "r3") == (s1, None)
    wt = d / "main_repo" / ".git" / "worktrees" / "w"; wt.mkdir(parents=True)
    (wt / "HEAD").write_text("ref: refs/heads/feat\n"); (wt / "commondir").write_text("../..\n")
    (d / "main_repo" / ".git" / "refs" / "heads").mkdir(parents=True); (d / "main_repo" / ".git" / "refs" / "heads" / "feat").write_text(s2)
    (d / "r4").mkdir(); (d / "r4" / ".git").write_text(f"gitdir: {wt}\n")
    assert B.git_version(d / "r4") == (s2, "refs/heads/feat")
    (d / "r5").mkdir()
    old = os.environ.pop("CPT_GIT_COMMIT", None)
    try:
        assert B.git_version(d / "r5") == (None, None)
        os.environ["CPT_GIT_COMMIT"] = s1
        assert B.git_version(d / "r5") == (s1, None)
    finally:
        os.environ.pop("CPT_GIT_COMMIT", None)
        if old is not None:
            os.environ["CPT_GIT_COMMIT"] = old


def test_out_dir(d: Path):
    """既存の --out には書かない。--overwrite のときだけ上書きし、前の by_layer を消す。止まる場合は前の出力を消さない"""
    cfg = fixture(d)
    out = d / "out"; out.mkdir()                                           # 空の置き場には書ける
    run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    h1 = sha(out / "train.jsonl")
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short", ok=False)
    assert p.returncode and "既に存在する" in p.stderr and sha(out / "train.jsonl") == h1, p.stderr
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--overwrite", ok=False)   # 量の不足で止まる
    assert p.returncode and "量が足りない" in p.stderr and (out / "manifest.json").exists() and sha(out / "train.jsonl") == h1
    (out / "by_layer" / "old_layer.jsonl").write_text("{}\n", encoding="utf-8")
    cfg["layers"]["adjacent2"] = cfg["layers"].pop("adjacent")
    run(BUILD, "build", "--config", save(d, cfg), "--out", str(out), "--allow-short", "--overwrite")
    assert sorted(x.name for x in (out / "by_layer").iterdir()) == ["adjacent2.jsonl", "main.jsonl", "replay.jsonl"]
    assert set(json.load(open(out / "manifest.json"))["layers"]) == {"main", "replay", "adjacent2"} and not list(out.glob("*.tmp"))
    (d / "file_out").write_text("x", encoding="utf-8")
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "file_out"), "--allow-short", "--overwrite", ok=False)
    assert p.returncode and "ファイルである" in p.stderr


def test_messages(d: Path):
    """止めるときの文と plan の警告の行は である体 で、理由は括弧に入れる (「…を読み込めない (理由)。」)"""
    cfg = fixture(d)
    for name, data in (("nai.yaml", None), ("broken.yaml", "name: [\n  a\n")):        # 設定ファイルが無い・YAML として読めない
        if data is not None:
            (d / name).write_text(data, encoding="utf-8")
        p = run(BUILD, "plan", "--config", str(d / name), ok=False)
        last = p.stderr.strip().splitlines()[-1]
        assert p.returncode and re.fullmatch(rf"設定ファイル \S*{name} を読み込めない \([^\n]+\)。", last), p.stderr
    assert "を読み込めない (No such file or directory)。" in run(BUILD, "plan", "--config", str(d / "nai.yaml"), ok=False).stderr
    held = d / "holdout.txt"                     # 評価用の除外文書の一覧が無い・文書 ID がない・UTF-8 でない
    for data, msg in ((None, "を読み込めない (No such file or directory)。"), (b"# memo\n", "に文書 ID がない。"), (b"\xff", "を読み込めない ('utf-8'")):
        held.unlink(missing_ok=True)
        if data is not None:
            held.write_bytes(data)
        p = run(BUILD, "plan", "--config", str(d / "cfg.yaml"))
        line = [x for x in p.stdout.splitlines() if "holdout.txt" in x]
        assert len(line) == 1 and msg in line[0] and line[0].endswith("。この一覧の文書を除外せずに計算した (build では停止する)。"), p.stdout
        p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(d / "o"), "--allow-short", ok=False)
        assert p.returncode and msg in p.stderr and not (d / "o").exists(), p.stderr
    held.write_text("DS-07\n", encoding="utf-8")
    c = dict(cfg, exclude_chunks_files=[str(d / "nai_eval.jsonl")], exclude_doc_files=["x.txt"])   # 評価用のチャンクが無い・知らない鍵
    p = run(BUILD, "plan", "--config", save(d, c, "c.yaml"))
    assert any(x.endswith("を読み込めない (No such file or directory)。この指定による除外をせずに計算した (build では停止する)。")
               and "nai_eval.jsonl" in x for x in p.stdout.splitlines()), p.stdout
    assert any(x.endswith("exclude_docs_files の誤りか。この設定のまま計算した (build では停止する)。") for x in p.stdout.splitlines()), p.stdout


def test_sog_too_long(d: Path):
    """系列長を超える SoG は分けずに使わない (分けると問いと答えが別の系列に入る)。本数を表と manifest に残す。split_long も SoG は分けない"""
    import build_training_corpus as B
    fixture(d)
    text = "\n".join(f"叙述の段落 {k} である。" + "参照先の規定を読み、手順をたどる。" * 6 for k in range(12)) + "\n問: 手順は何か。\n答: 最後の段落による。"
    w(d / "sog.jsonl", rows(d / "sog.jsonl") + [{"text": text, "doc": "DS-01", "src_key": "m5", "kind": "sog_cot"}])
    out = d / "out"
    p = run(BUILD, "build", "--config", str(d / "cfg.yaml"), "--out", str(out), "--allow-short")
    man = json.load(open(out / "manifest.json"))
    assert man["selection"]["main"]["sog_too_long"] == 1 and man["layers"]["main"]["long_texts_split"] == 0, man["selection"]["main"]
    assert not any("叙述の段落" in r["text"] for r in rows(out / "by_layer" / "main.jsonl"))
    assert "系列長を超える SoG 1 本を除外" in p.stdout and any("系列長" in x and "SoG" in x for x in man["warnings"]), p.stdout
    counter = B.Counter_({"ratio": 0.5})
    rec = {"text": text, "n": counter.count([text])[0], "kind": "sog", "role": "augmented"}
    assert rec["n"] > 512 and B.split_long([rec], 512, counter) == ([rec], 0)


def test_split_blank_lines(d: Path):
    """長い文章を分けた断片には、既定では空行を入れない (従来と同じ出力)。pack.keep_blank_lines: true のときだけ、段落の間の空行を
    残す (分けた断片の先頭と末尾の空行だけを除く)。設定は manifest.json の pack に残す"""
    import build_training_corpus as B
    counter = B.Counter_({"ratio": 0.5})
    text = "\n\n".join(f"第 {k} 段落である。" + "本文を続ける。" * 10 for k in range(20))
    rec = {"text": text, "n": counter.count([text])[0], "kind": "replay", "role": "original", "ord": 0}
    out, n = B.split_long([rec], 200, counter, keep_blank_lines=True)
    assert n == 1 and len(out) >= 3 and all(r["n"] <= 200 for r in out), [r["n"] for r in out]
    assert all(r["text"] == r["text"].strip("\n") for r in out) and all("\n\n" in r["text"] for r in out)
    assert "\n\n".join(r["text"] for r in out) == text, "分けたときに段落の区切りが崩れた"
    # 既定 (false): 空行と空白だけの行を除き、空でない行を 1 行ずつ足して分ける (従来の分け方)
    paras = [u for u in (text + "\n \n\t").split("\n") if u.strip()]
    rec2 = dict(rec, text=text + "\n \n\t")
    for out0, n0 in (B.split_long([rec2], 200, counter), B.split_long([rec2], 200, counter, keep_blank_lines=False)):
        assert n0 == 1 and len(out0) >= 3 and all(r["n"] <= 200 for r in out0), [r["n"] for r in out0]
        assert not any("\n\n" in r["text"] or not all(u.strip() for u in r["text"].split("\n")) for r in out0)
        assert "\n".join(r["text"] for r in out0) == "\n".join(paras)
    # build: 既定は空行を入れず (false と同じ出力)、true で残す。manifest.json の pack に残す。true・false 以外は止める
    cfg = fixture(d)
    longs = [{"text": "\n\n".join(f"長い文章 {i} の第 {k} 段落である。" + "一般の話題を述べる。" * 12 for k in range(30)), "kind": "replay"}
             for i in range(5)]
    w(d / "rep.jsonl", longs + [{"text": sent("R", i, 300), "kind": "replay"} for i in range(200)])
    res = {}
    for kb in (None, False, True):
        c = json.loads(json.dumps(cfg))
        if kb is not None:
            c["pack"]["keep_blank_lines"] = kb
        o = d / f"o_{kb}"
        run(BUILD, "build", "--config", save(d, c, f"kb_{kb}.yaml"), "--out", str(o), "--allow-short")
        man = json.load(open(o / "manifest.json"))
        pieces = [r["text"] for r in rows(o / "by_layer" / "replay.jsonl") if "長い文章" in r["text"]]
        res[kb] = (man["pack"]["keep_blank_lines"], sha(o / "train.jsonl"), sum(t.count("\n\n") for t in pieces),
                   man["layers"]["replay"]["long_texts_split"], len(pieces))
    assert (res[None][0], res[False][0], res[True][0]) == (False, False, True), res
    assert res[None][1] == res[False][1] != res[True][1], res
    assert res[None][2] == 0 and res[True][2] > 0 and res[None][3] == res[True][3] == 5 and res[None][4] > 5, res
    c = json.loads(json.dumps(cfg)); c["pack"]["keep_blank_lines"] = "false"
    p = run(BUILD, "build", "--config", save(d, c, "kb_bad.yaml"), "--out", str(d / "o_bad"), "--allow-short", ok=False)
    assert p.returncode and "pack.keep_blank_lines は true か false で書く" in p.stderr and not (d / "o_bad").exists(), p.stderr


def test_need_module(d: Path):
    """試験を飛ばすのはモジュールが無いときだけ。入っているのに読み込めない (依存の版が合わない) ときは失敗にする"""
    pkg = d / "broken_mod_for_test"; pkg.mkdir()
    (pkg / "__init__.py").write_text('raise ImportError("依存の版が合わない (試験用)")\n', encoding="utf-8")
    sys.path.insert(0, str(d))
    try:
        assert need_module("no_such_module_for_test_xyz") is False
        try:
            need_module("broken_mod_for_test")
        except ImportError as e:
            assert "依存の版が合わない" in str(e)
        else:
            raise AssertionError("読み込めないモジュールを、無いとして飛ばしている")
    finally:
        sys.path.remove(str(d)); sys.modules.pop("broken_mod_for_test", None)


TESTS = (test_build, test_holdout_file_required, test_multi_doc_holdout, test_split_long, test_doc_order, test_short,
         test_assumed_original, test_missing_input, test_fetch, test_holdout_ids, test_config_keys, test_eval_chunks,
         test_eval_questions, test_kind_family, test_kind_share_fill, test_kind_share_zero, test_sog_dedup, test_manifest_provenance,
         test_git_version, test_out_dir, test_messages, test_sog_too_long, test_split_blank_lines, test_need_module)


if __name__ == "__main__":
    want = set(sys.argv[1:])
    unknown = want - {fn.__name__ for fn in TESTS}
    if unknown:
        raise SystemExit(f"試験の名前が無い: {sorted(unknown)}")
    n = 0
    for fn in TESTS:
        if want and fn.__name__ not in want:
            continue
        with tempfile.TemporaryDirectory() as td:
            r = fn(Path(td)); n += 1
            print(f"OK {fn.__name__}" + ("" if r is not False else " (一部を飛ばした)"))
    print(f"{n} 件の試験が通った")
