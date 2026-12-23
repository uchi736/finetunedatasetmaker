#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""holdout.py (評価用の除外文書の一覧・評価用のチャンクとの重なり・設問の類似) の試験 (2026-12-23)。
架空のデータだけで動き、標準ライブラリだけを使う。LLM は呼ばない。

  docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" \\
      cpt-pipeline-augment:dev python3 scripts/augment/test_holdout.py   # 全部。末尾に test_cli などの名前を付けると一部だけ
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import holdout as H  # noqa: E402

K = H.SHINGLE
POOL = [chr(0x4E00 + k) for k in range(2000)]      # 漢字 2,000 字。20 字の並びが偶然に一致することは無い


def rnd(rng: random.Random, n: int, pool=POOL) -> str:
    return "".join(rng.choice(pool) for _ in range(n))


def write(path: Path, data) -> Path:
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


def jsonl(path: Path, rows) -> Path:
    return write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def raises(exc, fn, *args, **kw) -> BaseException:
    try:
        fn(*args, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} が上がらない: {fn.__name__}{args}")


# ---------------------------------------------------------------- 除外一覧
def test_read_doc_list():
    """BOM・注記の行・行末の注記・区切り (空白・「,」・「、」・全角の空白)・順序と重複"""
    with tempfile.TemporaryDirectory() as td:
        p = write(Path(td) / "holdout.txt",
                  "\ufeffAB-101\n"                       # BOM 付きの先頭の行
                  "# 評価用に取り置く文書\n"
                  "   # 字下げした注記の行\n"
                  "\n  \n"
                  "AB-102  # 行末の注記\n"
                  "AB-103 AB-104,AB-105、AB-106\u3000AB-107\n"
                  "AB-101\n"                             # 重複
                  "AB#108\n"                             # 空白の後でない # は ID の一部
                  "\t＃ 全角の # の注記\n"
                  "AB-109\t＃ 全角の # の行末の注記\r\n"
                  "AB-110 ,, AB-111\n")
        assert H.read_doc_list(p) == ["AB-101", "AB-102", "AB-103", "AB-104", "AB-105", "AB-106", "AB-107",
                                      "AB#108", "AB-109", "AB-110", "AB-111"], H.read_doc_list(p)
        assert H.read_doc_list(str(p)) == H.read_doc_list(p)                 # 文字列のパスでもよい
        # ID が 1 つも無いときだけ空のリスト
        assert H.read_doc_list(write(Path(td) / "empty.txt", "")) == []
        assert H.read_doc_list(write(Path(td) / "bom.txt", "\ufeff\n")) == []
        assert H.read_doc_list(write(Path(td) / "comment.txt", "# 注記だけ\n  # 注記\n")) == []


def test_read_doc_list_errors():
    """ファイルが無い・読めない・UTF-8 でないときは、空の一覧にせず例外を上げる"""
    with tempfile.TemporaryDirectory() as td:
        e = raises(OSError, H.read_doc_list, Path(td) / "nai.txt")
        assert isinstance(e, FileNotFoundError), e
        raises(OSError, H.read_doc_list, td)                                  # フォルダー
        raises(OSError, H.read_doc_list, "")                                  # パスが空
        raises(UnicodeDecodeError, H.read_doc_list, write(Path(td) / "sjis.txt", "AB-101 評価用\n".encode("cp932")))
        raises(UnicodeDecodeError, H.read_doc_list, write(Path(td) / "utf16.txt", "AB-101\n".encode("utf-16")))


def test_read_doc_list_known_docs():
    """docs を渡すと、空白や「,」を含む文書 ID の行は区切らない (渡さなければ区切る)"""
    with tempfile.TemporaryDirectory() as td:
        p = write(Path(td) / "holdout.txt", "AB-201 試験 報告\nAB-202,改訂版  # 注記\nAB-203 AB-204\n# AB-205 注記\n")
        docs = {"AB-201 試験 報告", "AB-202,改訂版", "AB-203", "AB-204", "AB-205"}
        assert H.read_doc_list(p, docs) == ["AB-201 試験 報告", "AB-202,改訂版", "AB-203", "AB-204"]
        assert H.read_doc_list(p) == ["AB-201", "試験", "報告", "AB-202", "改訂版", "AB-203", "AB-204"]
        assert H.read_doc_list(p, []) == H.read_doc_list(p)


def test_match_docs():
    """コーパスにある ID の集合と、無い ID (一覧の順、重複なし)。照合は完全一致"""
    ids = ["AB-101", "AB-999", "ＡＢ-102", "AB-102", "AB-999", "ab-103"]
    docs = ["AB-101", "AB-102", "AB-103", "AB-101"]
    for d in (docs, set(docs), dict.fromkeys(docs), iter(docs)):
        matched, unknown = H.match_docs(ids, d)
        assert matched == {"AB-101", "AB-102"} and unknown == ["AB-999", "ＡＢ-102", "ab-103"], (matched, unknown)
    assert H.match_docs([], docs) == (set(), [])
    assert H.match_docs(["AB-101"], []) == (set(), ["AB-101"])


# ---------------------------------------------------------------- 評価用のチャンク
def test_load_eval_texts():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p = write(d / "eval.jsonl", "\ufeff" + json.dumps({"text": "本文 1"}, ensure_ascii=False) + "\n\n"
                  + json.dumps({"content": "本文 2"}, ensure_ascii=False) + "\n"
                  + json.dumps({"text": "  ", "content": "本文 3"}, ensure_ascii=False) + "\n"
                  + json.dumps({"id": 4, "question": "設問"}, ensure_ascii=False) + "\n"      # 本文の無い行は飛ばす
                  + json.dumps({"text": "本文\u2028の途中\u0085に改行に似た字"}, ensure_ascii=False) + "\r\n")
        assert H.load_eval_texts(p) == ["本文 1", "本文 2", "本文 3", "本文\u2028の途中\u0085に改行に似た字"], H.load_eval_texts(p)
        # 壊れた行は行番号を示す
        e = raises(ValueError, H.load_eval_texts, write(d / "broken.jsonl", '{"text": "a"}\n\n{"text": "b"\n'))
        assert "broken.jsonl の 3 行目" in str(e), e
        e = raises(ValueError, H.load_eval_texts, write(d / "list.jsonl", '["a"]\n'))
        assert "1 行目" in str(e) and "オブジェクト" in str(e), e
        e = raises(ValueError, H.load_eval_texts, write(d / "num.jsonl", '{"text": 12}\n'))
        assert "1 行目の text" in str(e), e
        # 本文が無い・空のファイル
        for name, data in (("qa.jsonl", '{"question": "設問", "answer": "答え"}\n'), ("empty.jsonl", ""), ("blank.jsonl", "\n\n")):
            e = raises(ValueError, H.load_eval_texts, write(d / name, data))
            assert name in str(e) and "本文" in str(e), e
        e = raises(ValueError, H.load_eval_texts, write(d / "sjis.jsonl", '{"text": "本文"}\n'.encode("utf-8") + '{"text": "評価"}\n'.encode("cp932")))
        assert "sjis.jsonl の 2 行目を UTF-8 として" in str(e), e
        raises(OSError, H.load_eval_texts, d / "nai.jsonl")


def test_norm_and_body():
    assert H.norm("ＡＢ－１０１\u3000## 見出し\n\t本文 #3 ＃4") == "AB-101見出し本文34"
    assert H.norm(None) == "" and H.norm("") == ""
    assert H.body("[AB-101 > 第 1 節]\n本文\n次の行") == "本文\n次の行"
    assert H.body("[AB-101 > 第 1 節] \n本文") == "本文"
    assert H.body("[注] 本文\n次の行") == "[注] 本文\n次の行"                # 行末が ] でなければパンくずではない
    assert H.body("[AB-101 > 第 1 節]") == "[AB-101 > 第 1 節]"              # 1 行だけなら残す
    assert H.body({"text": "[AB-101]\n本文"}) == "本文" and H.body({"content": "本文"}) == "本文"


def test_load_eval_questions():
    """評価の設問は question、無ければ query、text。空行と設問の無い行は飛ばす。壊れた行は行番号を示し、
    設問が 1 つも無ければ ValueError、ファイルが無ければ OSError"""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rows = ({"question": "問: 設問 1", "query": "使わない", "text": "使わない"}, {"query": "設問 2", "text": "使わない"},
                {"question": " ", "text": "設問 3"}, {"id": 4, "answer": "設問の無い行"})
        p = write(d / "q.jsonl", "\ufeff" + "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n\n  \n"
                  + json.dumps({"text": "設問 5"}, ensure_ascii=False) + "\r\n")
        assert H.load_eval_questions(p) == ["問: 設問 1", "設問 2", "設問 3", "設問 5"], H.load_eval_questions(p)
        assert H.load_eval_questions(str(p)) == H.load_eval_questions(p)
        e = raises(ValueError, H.load_eval_questions, write(d / "broken.jsonl", '{"question": "a"}\n\n{"question": "b"\n'))
        assert "broken.jsonl の 3 行目" in str(e), e
        e = raises(ValueError, H.load_eval_questions, write(d / "num.jsonl", '{"question": 12}\n'))
        assert "1 行目の question" in str(e), e
        for name, data in (("chunks.jsonl", '{"content": "本文"}\n'), ("empty.jsonl", ""), ("blank.jsonl", "\n\n")):
            e = raises(ValueError, H.load_eval_questions, write(d / name, data))
            assert f"評価の設問の一覧 {name} に設問" in str(e), e
        e = raises(OSError, H.load_eval_questions, d / "nai.jsonl")
        assert isinstance(e, FileNotFoundError), e


# ---------------------------------------------------------------- 本文の重なり
def test_overlap_share():
    """書式の違い (空白・改行・全角・見出しの #・パンくず) を除けば同じ文章、2 つの評価用チャンクにまたがる文章"""
    rng = random.Random(1)
    e0 = rnd(rng, 300) + "12.5MPa" + rnd(rng, 300)
    e1, e2 = rnd(rng, 500), rnd(rng, 500)
    t_same = "[AB-101 > 第 1 節]\n## " + e0[:100] + "\n\n" + " ".join([e0[100:300], "１２．５ＭＰａ", e0[307:]])
    # 評価用の分割と違う分割: e1 の後半 160 字と e2 の前半 140 字 (どちらか 1 つだけなら半分未満)
    t_cross = e1[340:] + e2[:140] + rnd(rng, 100)
    r = H.overlap([t_same, t_cross, rnd(rng, 600)], [e1, e0, e2])
    assert r[0] == {"eval": 1, "reason": "share", "value": 1.0}, r
    n = len(t_cross) - K + 1
    assert r[1] == {"eval": 0, "reason": "share", "value": ((160 - K + 1) + (140 - K + 1)) / n}, r
    assert 2 not in r
    # 評価用の側も、パンくずと書式の違いを除いて照らす
    r = H.overlap([e0], [t_same])
    assert r == {0: {"eval": 0, "reason": "share", "value": 1.0}}, r


def test_overlap_span_and_rechunk():
    """続けて同じ部分 (50 字ちょうどで当たり、49 字では当たらない)、評価用のチャンクが大きいチャンクの一部や 2 つのチャンクに入る場合"""
    rng = random.Random(2)
    e3, e5 = rnd(rng, 600), rnd(rng, 1000)
    t49 = rnd(rng, 400) + "。" + e3[200:249] + "。" + rnd(rng, 400)
    t50 = rnd(rng, 400) + "。" + e3[200:250] + "。" + rnd(rng, 400)
    ca = rnd(rng, 800) + e5[:500]                       # 評価用チャンクの前半 (チャンクの側から見ると 4 割)
    cb = e5[500:] + rnd(rng, 800)                       # 後半
    cc = rnd(rng, 1500) + "。" + e3 + "。" + rnd(rng, 1500)   # 評価用チャンクの全部を含む大きいチャンク (1 割強)
    r = H.overlap([t49, t50, ca, cb, cc], [e3, e5])
    assert 0 not in r, r
    assert r[1] == {"eval": 0, "reason": "span", "value": 50.0}, r
    assert r[2] == {"eval": 1, "reason": "span", "value": 500.0} and r[3] == {"eval": 1, "reason": "span", "value": 500.0}, r
    assert r[4] == {"eval": 0, "reason": "span", "value": 600.0}, r
    # チャンクの側から見た割合だけ (従来の guards.heldout_indices と同じ判定) では、1〜4 のどれも外れない
    r = H.overlap([t49, t50, ca, cb, cc], [e3, e5], min_span=None, min_contain=None)
    assert r == {}, r


def test_overlap_contain():
    """評価用チャンク 1 つの並びの 3 割以上を含む (続けて同じ部分は 50 字未満): 1〜2 字ずつ違う写し、短い評価用チャンクの分割"""
    rng = random.Random(3)
    e4, e6 = rnd(rng, 600), rnd(rng, 80)
    # 40 字ごとに 1 字違う写し (評価用の 360 字分)
    t_copy = rnd(rng, 1200) + "。" + "※".join(e4[k:k + 40] for k in range(0, 360, 40)) + "。"
    # 80 字の評価用チャンクが、2 つの大きいチャンクに 40 字ずつ入る
    cd = rnd(rng, 600) + "。" + e6[:40] + "。" + rnd(rng, 600)
    ce = rnd(rng, 600) + "。" + e6[40:] + "。" + rnd(rng, 600)
    r = H.overlap([t_copy, cd, ce], [e4, e6])
    size = len(e4) - K + 1
    assert r[0] == {"eval": 0, "reason": "contain", "value": 9 * (40 - K + 1) / size}, r
    assert r[1] == r[2] == {"eval": 1, "reason": "contain", "value": (40 - K + 1) / (80 - K + 1)}, r
    assert H.overlap([t_copy, cd, ce], [e4, e6], min_contain=None) == {}


def test_overlap_near_miss():
    """重ならないとする例: 同じ字を並べ替えた文章、19 字ずつの断片、30 字の定型句、罫線・点線、パンくずだけ、短い文章"""
    rng = random.Random(4)
    e7 = rnd(rng, 600)
    shuffled = "".join(rng.sample(e7, len(e7)))
    pieces = "。".join(e7[k:k + K - 1] for k in range(0, 600, K - 1))          # 20 字に満たない断片は数えない
    phrase = rnd(rng, 30)
    t_phrase = rnd(rng, 300) + phrase + rnd(rng, 300)
    e_phrase = rnd(rng, 300) + phrase + rnd(rng, 300)
    rule, dots = "|---" * 20, "." * 80
    t_rule = rnd(rng, 300) + rule + "。" + dots + rnd(rng, 300)
    e_rule = rnd(rng, 300) + rule + "。" + dots + rnd(rng, 300)
    crumb = "[" + rnd(rng, 30) + " > " + rnd(rng, 30) + "]\n"                  # 正規化した後も 60 字を超えるパンくず
    t_crumb, e_crumb = crumb + rnd(rng, 400), crumb + rnd(rng, 400)
    texts = [shuffled, pieces, t_phrase, t_rule, t_crumb, "短い本文", "", None, e7[:K - 1]]
    assert H.overlap(texts, [e7, e_phrase, e_rule, e_crumb]) == {}
    # 罫線と点線 (共通部分は 161 字) は索引に入らない
    assert all(len(set(g)) >= 5 for g in H._index([e_rule])[1]) and H._index([rule + dots]) == ([0], {})
    # 同じ定型句を繰り返す評価用チャンク: 文章が定型句を 1 回含むだけでは、評価用の側から見た割合は大きくならない
    p30 = rnd(rng, 30)
    e_rep = rnd(rng, 200) + p30 * 10 + rnd(rng, 200)
    assert H.overlap([rnd(rng, 800) + p30 + rnd(rng, 800)], [e_rep]) == {}
    # 長い用語 (24 字) を繰り返すだけの短い文章も、文章の側から見た割合は大きくならない
    term = rnd(rng, 24)
    assert H.overlap(["".join(term + rnd(rng, 15) for _ in range(4))], [rnd(rng, 300) + term + rnd(rng, 300)]) == {}


def test_overlap_options():
    rng = random.Random(5)
    e = rnd(rng, 600)
    t = rnd(rng, 400) + e[:100] + rnd(rng, 400)
    assert H.overlap([t], [e])[0]["reason"] == "span"
    assert H.overlap([t], [e], min_span=None, min_contain=None) == {}
    assert H.overlap([t], [e], min_span=101) == {} and H.overlap([t], [e], min_span=100)[0]["value"] == 100.0
    assert H.overlap([t], [e], min_span=None, min_contain=0.1)[0] == {"eval": 0, "reason": "contain", "value": 81 / 581}
    # チャンクの dict も受け付ける
    assert H.overlap([{"text": t}, {"content": t}], [{"text": e}]).keys() == {0, 1}
    assert H.overlap([], [e]) == {} and H.overlap([t], []) == {}
    for kw in (dict(min_span=19), dict(min_span=50.5), dict(min_span=True), dict(min_share=0), dict(min_share=1.5),
               dict(min_contain=-0.1), dict(min_span=None, min_share=None, min_contain=None)):
        raises(ValueError, H.overlap, [t], [e], **kw)
    # 評価用のチャンクがあるのに照合に使える本文が無い (短い・罫線だけ) ときは、黙って何も外さないのではなく止める
    e2 = raises(ValueError, H.overlap, [t], ["短い評価用の本文", "-" * 100])
    assert "照合に使えない" in str(e2), e2
    assert H.overlap([t], ["短い評価用の本文", e]).keys() == {0}             # 一部だけ短いなら、短いものを除いて照らす


def _lcs(a: str, b: str) -> int:
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        s = {b[p:p + mid] for p in range(len(b) - mid + 1)}
        if any(a[x:x + mid] in s for x in range(len(a) - mid + 1)):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _naive(t: str, E: list[str]):
    """_measure と同じ値を、総当たりで求める"""
    G = {t[x:x + K] for x in range(len(t) - K + 1)}
    Ej = [{e[p:p + K] for p in range(len(e) - K + 1) if len(set(e[p:p + K])) >= 5} for e in E]
    every = set().union(*Ej)
    if not G & every:
        return None, [len(s) for s in Ej]
    have = {j: len(G & s) for j, s in enumerate(Ej) if G & s}
    return (len(G & every) / len(G), have, {j: _lcs(t, E[j]) for j in have}), [len(s) for s in Ej]


def test_overlap_matches_naive():
    """索引を使う計算が、総当たりの計算と一致する (乱数で作った 300 通り)"""
    rng = random.Random(6)
    pool = POOL[:60]
    hits = 0
    for _ in range(300):
        E = [rnd(rng, rng.randint(15, 300), pool) for _ in range(rng.randint(1, 4))]
        parts = []
        for _ in range(rng.randint(1, 7)):
            if rng.random() < 0.65:
                e = rng.choice(E)
                a = rng.randrange(len(e))
                part = list(e[a:a + rng.randint(5, 150)])
                if part and rng.random() < 0.3:                     # 1 字違う写し
                    part[rng.randrange(len(part))] = rng.choice(pool)
                parts.append("".join(part))
            else:
                parts.append(rnd(rng, rng.randint(1, 60), pool))
        t = "".join(parts)
        size, occ = H._index(E)
        want, want_size = _naive(t, E)
        assert size == want_size, (size, want_size)
        got = H._measure(H.norm(t), occ) if len(t) >= K else None
        assert got == want, (t, E, got, want)
        hits += got is not None
    assert hits > 150, hits


def test_overlap_performance():
    """5,000 件の文章 × 50 件の評価用チャンクが数秒で終わる (重なる 100 件は全部拾う)"""
    rng = random.Random(7)
    ev = [rnd(rng, 1000) for _ in range(50)]
    texts = [f"[AB-{i % 300:03d} > 第 1 節]\n" + rnd(rng, 600) for i in range(5000)]
    planted = set(range(0, 5000, 50))
    for k in planted:
        texts[k] = texts[k][:300] + ev[k % 50][100:400] + texts[k][300:]
    t0 = time.time()
    r = H.overlap(texts, ev)
    dt = time.time() - t0
    assert set(r) == planted and all(r[k]["eval"] == k % 50 for k in planted), sorted(set(r) ^ planted)[:5]
    assert dt < 10, f"{dt:.1f} 秒"
    print(f"   overlap 5,000 件 × 50 件: {dt:.2f} 秒")


# ---------------------------------------------------------------- 問いの類似
def test_questions():
    assert H.questions("前置き\n問: 給水の量はいくつか。\n推論:\n1. 根拠。\n答え: 3 である。") == ["給水の量はいくつか。"]
    assert H.questions("\u3000問： 全角の記号の問い。\r\n") == ["全角の記号の問い。"]
    assert H.questions("  Q: What is the design pressure?") == ["What is the design pressure?"]
    assert H.questions("Ｑ：全角の Q の問い。") == ["全角の Q の問い。"]
    assert H.questions("問題: 問いの行ではない。\n質問: これも違う。\nQ値の説明。\nq: 小文字。\n問:\n問:   \n本文 問: 行の途中") == []
    assert H.questions(None) == [] and H.questions("") == []


def _jaccard_all(train, evq, thr, n):
    """question_overlap と同じ値を、総当たりで求める"""
    EQ = []
    for q in evq:
        s = unicodedata.normalize("NFKC", q)
        m = H._QUESTION.match(s)
        EQ.append(H._grams(H.norm(s[m.end():] if m else s), n))
    best = {}
    for i, t in enumerate(train):
        for q in H.questions(t):
            A = H._grams(H.norm(q), n)
            for j, B in enumerate(EQ):
                if A and B:
                    v = len(A & B) / len(A | B)
                    if v >= thr and v > best.get((i, j), 0):
                        best[(i, j)] = v
    return [(i, j, v) for (i, j), v in sorted(best.items())]


def test_question_overlap():
    train = ["前置きの本文。\n問: 給水ポンプの選定書の保存年限は、どの文書のどこに置かれているか。\n推論:\n1. 根拠。\n答え: AB-101 の 7 である。",
             "\u3000問： 空気圧縮機の選定結果を承認するのは誰か。",
             "Q: What is the design pressure of the vessel?",
             "問題: これは問いの行ではない。\n質問: これも問いの行ではない。",
             "本文だけで問いが無い。",
             "問: 全く別の内容を尋ねる問いである。\n問: 給水ポンプの選定書の保存年限はどこに置かれているか。",
             "Ｑ：圧力容器の胴の厚さはどう決めるか。"]
    evq = ["給水ポンプの選定書の保存年限は、どの文書のどこに置かれているか。",
           "問: 空気圧縮機の選定結果を承認するのは誰か。",               # 設問の側の「問:」は除いて比べる
           "What is the design pressure of the vessel?",
           "無関係の設問である。",
           "圧力容器の胴の厚さはどう決めるか"]
    r = H.question_overlap(train, evq)
    assert r == _jaccard_all(train, evq, 0.6, 3), r
    assert [(i, j) for i, j, _ in r] == [(0, 0), (1, 1), (2, 2), (5, 0), (6, 4)], r
    assert r[0][2] == r[1][2] == r[2][2] == 1.0 and 0.6 <= r[3][2] < 1 and 0.9 < r[4][2] < 1, r
    assert H.question_overlap(train, evq, threshold=0.99) == [(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]
    assert H.question_overlap(train, []) == [] and H.question_overlap([], evq) == []
    for kw in (dict(threshold=0), dict(threshold=1.5), dict(ngram=0), dict(ngram=True), dict(ngram=2.5)):
        raises(ValueError, H.question_overlap, train, evq, **kw)


def test_question_overlap_matches_naive():
    """接頭辞で絞り込む計算が、総当たりの Jaccard と一致する (閾値と n を変えて)"""
    rng = random.Random(8)
    pool = POOL[:30]
    evq = [rnd(rng, rng.randint(1, 50), pool) for _ in range(120)] + ["", "問: "]
    train = []
    for _ in range(400):
        lines = []
        for _ in range(rng.randint(1, 3)):
            q = list(rng.choice(evq) if rng.random() < 0.7 else rnd(rng, rng.randint(1, 50), pool))
            for _ in range(int(len(q) * rng.random() * 0.5)):            # 置き換え・挿入・削除
                k = rng.randrange(len(q) + 1)
                op = rng.random()
                if op < 0.4 and k < len(q):
                    q[k] = rng.choice(pool)
                elif op < 0.7:
                    q.insert(k, rng.choice(pool))
                elif k < len(q):
                    del q[k]
            lines.append(rng.choice(["問: ", "問：", "  Q: ", "本文 "]) + "".join(q))
        train.append("\n".join(lines))
    for thr in (0.3, 0.6, 0.9, 1.0):
        for n in (2, 3):
            got, want = H.question_overlap(train, evq, threshold=thr, ngram=n), _jaccard_all(train, evq, thr, n)
            assert got == want, (thr, n, len(got), len(want))
    print(f"   似た問い (閾値 0.6): {len(H.question_overlap(train, evq))} 組")


def test_question_overlap_performance():
    rng = random.Random(9)
    pool = POOL[:300]
    evq = [rnd(rng, 40, pool) for _ in range(300)]
    train = [f"本文。\n問: {rnd(rng, 40, pool)}\n答え: なし。" for _ in range(20000)]
    for k in range(0, 20000, 200):
        train[k] = f"問: {evq[k % 300][:38]}\n答え: なし。"
    t0 = time.time()
    r = H.question_overlap(train, evq)
    dt = time.time() - t0
    assert {i for i, _, _ in r} == set(range(0, 20000, 200)), len(r)
    assert dt < 10, f"{dt:.1f} 秒"
    print(f"   question_overlap 20,000 件 × 300 件: {dt:.2f} 秒")


# ---------------------------------------------------------------- コマンド
def run(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "holdout.py"), *map(str, args)], capture_output=True, text=True, timeout=120)


def test_cli():
    rng = random.Random(10)
    e = rnd(rng, 400)
    q = "給水ポンプの選定書の保存年限はどこに置かれているか。"
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        texts = jsonl(d / "train.jsonl", [{"text": "[AB-101 > 第 1 節]\n" + e}, {"text": rnd(rng, 400)}, {"id": 3},
                                          {"text": f"{rnd(rng, 100)}\n問: {q}\n答え: AB-102 の 5.3 である。"}])
        ev = jsonl(d / "eval.jsonl", [{"text": e}, {"text": "短い本文"}])
        qs = jsonl(d / "eval_qa.jsonl", [{"question": q, "answer": "5.3"}, {"question": "無関係の設問である。"}])
        p = run("check", "--texts", texts, "--eval", ev, "--questions", qs)
        assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)
        for s in ("文章: 3 件 (train.jsonl。本文の無い行 1 件)", "評価用のチャンク: 2 件 (eval.jsonl。短くて照らさないもの 1 件)",
                  "評価用のチャンクと重なる文章: 1 件 (share 1・span 0・contain 0)。重なりのある評価用のチャンク: 1 件",
                  "問いの行: 1 件。評価の設問: 2 件。似た問いを持つ文章: 1 件"):
            assert s in p.stdout, (s, p.stdout)
        p = run("check", "--texts", texts, "--eval", ev, "--questions", qs, "--json")
        res = json.loads(p.stdout)
        assert p.returncode == 1 and res["overlap"]["count"] == 1 and res["overlap"]["by_reason"] == {"share": 1, "span": 0, "contain": 0}
        assert res["overlap"]["items"] == [{"line": 1, "eval_file": "eval.jsonl", "eval_line": 1, "reason": "share", "value": 1.0}]
        assert res["questions"]["items"] == [{"line": 4, "question": 0, "score": 1.0}] and res["texts"]["no_text"] == 1
        # 重なりが無ければ 0
        clean = jsonl(d / "clean.jsonl", [{"text": rnd(rng, 400)}])
        p = run("check", "--texts", clean, "--eval", ev)
        assert p.returncode == 0 and "評価用のチャンクと重なる文章: 0 件" in p.stdout and "問いの行" not in p.stdout, p.stdout
        # 評価用のチャンクを 2 つのファイルで渡す
        ev2 = jsonl(d / "eval2.jsonl", [{"text": rnd(rng, 300)}, {"content": rnd(rng, 50) + e[:200]}])
        res = json.loads(run("check", "--texts", texts, "--eval", ev2, "--eval", ev, "--json").stdout)
        assert res["eval"]["rows"] == 4 and res["overlap"]["items"][0]["eval_file"] == "eval.jsonl", res
        # 設問は question、無ければ query・text で読む (load_eval_questions)
        res = json.loads(run("check", "--texts", texts, "--eval", ev, "--questions", jsonl(d / "query.jsonl", [{"query": q}]), "--json").stdout)
        assert res["questions"]["rows"] == 1 and res["questions"]["items"] == [{"line": 4, "question": 0, "score": 1.0}], res
        # 入力を読めないときは 2 (空の結果にしない)
        for args, msg in ((("--texts", texts, "--eval", d / "nai.jsonl"), "nai.jsonl"),
                          (("--texts", write(d / "broken.jsonl", '{"text": "a"}\n{"text"\n'), "--eval", ev), "2 行目"),
                          (("--texts", texts, "--eval", jsonl(d / "qa.jsonl", [{"question": q}])), "本文がない"),
                          (("--texts", texts, "--eval", ev, "--questions", jsonl(d / "noq.jsonl", [{"answer": "5.3"}])),
                           "評価の設問の一覧 noq.jsonl に設問 (question・query・text) がない"),
                          (("--texts", texts, "--eval", ev, "--questions", d / "nai_q.jsonl"), "nai_q.jsonl"),
                          (("--texts", texts, "--eval", ev, "--min-span", 10), "min_span")):
            p = run("check", *args)
            assert p.returncode == 2 and msg in p.stderr and not p.stdout, (args, p.returncode, p.stdout, p.stderr)


# ---------------------------------------------------------------- 使い方の例
FORM = 'docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD"'


def test_examples_use_limited_container():
    """使い方の例は、制限付きの処理用コンテナ (メモリの上限・ネットワークなし・自分の利用者・読み取り専用のマウント) で動かす形にする。
    ホストの python3 で動かす例は書かない (check は大きな学習データも読む)"""
    for doc, cmd in ((H.__doc__, "scripts/augment/holdout.py check"), (__doc__, "scripts/augment/test_holdout.py")):
        flat = " ".join(doc.replace("\\\n", " ").split())
        assert f"{FORM} cpt-pipeline-augment:dev python3 {cmd}" in flat, doc[:500]
        assert not [x for x in doc.splitlines() if x.strip().startswith("python3 ")], doc[:500]


if __name__ == "__main__":
    only, n = sys.argv[1:], 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and (not only or name in only):
            t = time.time()
            fn()
            n += 1
            print(f"OK {name} ({time.time() - t:.1f} 秒)", flush=True)
    print(f"{n} 件の試験が通った")
