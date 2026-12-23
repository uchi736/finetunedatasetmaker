#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SoG の生成文の品質チェック (sog_agent_jobs.check_output) の試験 (2026-12-23)。

架空の小さなコーパスで、2026-12-23 の点検で足した検査を 1 つずつ確かめる。LLM は使わない。
  docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" \\
      cpt-pipeline-augment:dev python3 scripts/augment/test_sog_checks.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sog_agent_jobs as J  # noqa: E402


def corpus():
    """3 文書。AB-101 の 1 が AB-102 の 2 を参照し、AB-102 の 2 は自分の 7 と AB-103 の範囲を参照する。"""
    def chunk(doc, name, sec, body):
        return {"doc": doc, "title": doc, "section": f"{doc} > {name} > {sec}", "part": 0, "source": "test",
                "text": f"[{doc} > {name} > {sec}]\n{sec}\n\n{body}"}
    return [chunk("AB-101", "補機の規程", "1. 適用範囲",
                  "給水ポンプの余裕率は、AB-102 の 2 による。点検は 3 箇所で行い、記録は AB-102 の 5 及び 6 に従う。"
                  "保守の手順は DS-01 の 3 による。設備を是正するときは、作業の完了を確かめる。"),
            chunk("AB-102", "計算の規程", "2. 余裕率",
                  "給水ポンプの余裕率は 12.5 % とする。保管の期間は本規定の 7 に定める。計算書の様式は、様式 A102-1 とする。"
                  "確認の手順は AB-103 の 2 から 5 までによる。"),
            chunk("AB-103", "記録の規程", "3. 記録", "記録は 5 年間保管する。")]


C = corpus()
PATH = {"pid": "h1_ref-000001", "type": "cot", "hop": 1, "chunks": [0, 1], "labels": ["AB-101", "AB-102 の 2. 余裕率"], "link": "ref"}
GOOD = ("AB-101 は、給水ポンプの余裕率を AB-102 の 2 に委ねている。AB-102 の 2 は、余裕率を 12.5 % と定めている。"
        "点検を行う場所は 3 か所である。\n\n"
        "問: 給水ポンプの余裕率はいくつか。\n推論:\n1. AB-101 は余裕率を AB-102 の 2 によるとしている。\n"
        "2. AB-102 の 2 は余裕率を 12.5 % と定める。\n答え: 12.5 % である。")


def check(text, path=PATH):
    t, note, extra = J.check_output(C, path, text)
    return ("採用" if t is not None else note), extra


def rejected(text, reason, extra=None, path=PATH):
    got, ext = check(text, path)
    assert got == reason, (got, ext, text[:80])
    if extra is not None:
        assert ext == extra, (ext, extra)


def accepted(text, path=PATH):
    got, ext = check(text, path)
    assert got == "採用", (got, ext, text[:80])


def test_good_text_passes():
    accepted(GOOD)
    # 日本語でよく使う語 (具体的・目的・是正・完了・了解・比較的一定・一段と) は誤って拾わない
    accepted(GOOD.replace("点検を行う場所は", "具体的には、目的に照らして是正の完了を了解したうえで、比較的一定の間隔で一段と丁寧に点検する場所は"))
    # 直後がひらがなの「是」「了」は日本語の書き方 (中国語の語法として拾わない)
    for s in ("余裕率は是が非でも守る。", "この扱いを是とする。", "点検を了した後に記録する。"):
        accepted(GOOD.replace("点検を行う場所は", s + "点検を行う場所は"))
        assert J.chinese_usage(s, "") == [], s


def test_think_marks():
    rejected("<think>\nAB-101 を読む。\n</think>\n\n" + GOOD, "思考の区切りが残る", ["<think>", "</think>"])
    rejected("AB-101 と AB-102 を読み比べる。\n</think>\n\n" + GOOD, "思考の区切りが残る", ["</think>"])
    rejected("<|channel>thought\nAB-101 を読む。<channel|>" + GOOD, "思考の区切りが残る", ["<|channel>", "<channel|>"])
    rejected(GOOD + "<|im_end|>", "思考の区切りが残る", ["<|im_end|>"])
    # 区切りが外され、英語の思考だけが前に残る形
    rejected("Let me think about how the two documents are connected here.\n" + GOOD, "英文の混入")
    C2 = [dict(c) for c in C]
    C2[1]["text"] += "\nThe pump margin is defined in this document for every unit."
    t, note, _ = J.check_output(C2, PATH, GOOD + "\n\nThe pump margin is defined in this document for every unit.")
    assert t is not None, note                                  # 原文にある英語の並びは通す


def test_foreign_letters_and_kanji():
    rejected(GOOD.replace("点検を行う", "점검を行う"), "日本語に無い文字体系", ["점", "검"])
    rejected(GOOD.replace("点検を行う", "Проверкаを行う"), "日本語に無い文字体系")
    rejected(GOOD.replace("点検を行う", "点検㐂を行う"), "日本語に無い字", ["㐂"])        # CJK 拡張 A
    rejected(GOOD.replace("点検を行う", "规定の点検を行う"), "日本語に無い字", ["规"])                 # 簡体字 (従来の検査)
    accepted(GOOD.replace("点検を行う", "応力 σ と剝離・頰・充塡・\U00020b9f責に注意して点検を行う"))   # ギリシア文字と常用漢字
    assert J.foreign_kanji("剝頰塡\U00020b9f", "") == [] and J.foreign_kanji("㐂规", "") == ["㐂", "规"]


def test_chinese_usage():
    rejected(GOOD.replace("答え: 12.5 % である。", "答え: 是 12.5 %。"), "中国語の語法", ["是"])
    rejected(GOOD.replace("点検を行う場所は", "明白了。点検を行う場所は"), "中国語の語法", ["了"])
    rejected(GOOD.replace("余裕率を 12.5 % と定めている", "余裕率を 12.5 % 以下に、割合的一定以下に抑える"), "中国語の語法", ["的一定"])
    rejected(GOOD.replace("点検を行う場所は", "点検及其他を行う場所は"), "中国語の語法", ["其他"])
    rejected(GOOD.replace("点検を行う場所は", "一个の点検を行う場所は"), "中国語の語法", ["个"])
    assert J.chinese_usage("是否", "是正") == ["是"], "原文の是正は、是否を許す理由にならない"
    assert J.chinese_usage("以及", "以及") == [], "原文に同じ形があれば通す"
    assert J.chinese_usage("これ以上的確な表現は無い。", "") == [] and J.chinese_usage("以上的要求", "") == ["以上的"]


def test_small_numbers():
    rejected(GOOD.replace("3 か所である", "3 か所であり、3 か月ごとに確かめる"), "原文に無い数値", ["3か月"])
    rejected(GOOD.replace("3 か所である", "3 か所であり、2 回確かめる"), "原文に無い数値", ["2回"])
    rejected(GOOD.replace("3 か所である", "3 か所であり、5 ℃ と 2 kPa を確かめる"), "原文に無い数値", ["2kPa", "5°C"])
    rejected(GOOD.replace("3 か所である", "4 箇所である"), "原文に無い数値", ["4か所"])
    accepted(GOOD.replace("3 か所である", "3 箇所である"))                       # 表記の揺れはそろえる
    accepted(GOOD.replace("3 か所である", "三か所である"))
    assert J.new_small_numbers("作業は一段と丁寧にし、一本化する。", "") == [], "「一」だけの漢数字の語は数に読まない"
    assert J.new_small_numbers("作業を二回行う。", "") == ["2回"]


def test_document_numbers():
    rejected(GOOD.replace("点検を行う場所は", "DS-02 に従って点検を行う場所は"), "原文に無い文書番号", ["DS-02"])
    rejected(GOOD.replace("点検を行う場所は", "様式 A102-2 に記す点検の場所は"), "原文に無い文書番号", ["A102-2"])
    accepted(GOOD.replace("点検を行う場所は", "様式 A102-1 に記す点検の場所は"))
    accepted(GOOD.replace("AB-101 は、", "ＡＢ－１０１ は、"))                     # 全角で書いても同じ番号


def test_section_numbers():
    # 原文は「AB-102 の 2」。「の 3」に書き換えると、節番号は 10 以下の整数なので数値の照合では拾えない
    rejected(GOOD.replace("AB-102 の 2 に委ねている", "AB-102 の 3 に委ねている"), "原文に無い節番号", ["AB-102 の 3"])
    rejected(GOOD.replace("点検を行う場所は", "保守は DS-01 の 4 によるとされ、点検を行う場所は"), "原文に無い節番号", ["DS-01 の 4"])
    rejected(GOOD.replace("点検を行う場所は", "確認は AB-103 の 6 により、点検を行う場所は"), "原文に無い節番号", ["AB-103 の 6"])
    rejected(GOOD.replace("点検を行う場所は", "8 項によると、点検を行う場所は"), "原文に無い節番号", ["8 項"])
    accepted(GOOD.replace("点検を行う場所は", "保守は DS-01 の 3 によるとされ、点検を行う場所は"))
    accepted(GOOD.replace("点検を行う場所は", "AB-101 の 1. 適用範囲 では、点検を行う場所は"))       # 経路のチャンクの見出し
    accepted(GOOD.replace("点検を行う場所は", "保管の期間は AB-102 の 7 に定められ、点検を行う場所は"))  # 原文の「本規定の 7」
    accepted(GOOD.replace("点検を行う場所は", "記録は AB-102 の 6 に従い、点検を行う場所は"))         # 「5 及び 6」の 6
    accepted(GOOD.replace("点検を行う場所は", "確認は AB-103 の 4 により、点検を行う場所は"))         # 「2 から 5 まで」の 4
    accepted(GOOD.replace("点検を行う場所は", "AB-102 の 2 つの定めのうち、点検を行う場所は"))       # 数量は節番号ではない
    accepted(GOOD.replace("点検を行う場所は", "第 8 項とは別に、点検を行う場所は"))                   # 条の項は見ない
    accepted(GOOD.replace("点検を行う場所は", "5 項と 6 項に従い、点検を行う場所は"))


def test_template_copy_repetition():
    rejected(GOOD.replace("問: 給水ポンプの余裕率はいくつか。", "問: (叙述のつながりに基づく問い)"), "指示文の混入", ["(叙述のつながりに基づく問い)"])
    rejected(GOOD.replace("答え: 12.5 % である。", "答え: (最終の答え)"), "指示文の混入", ["(最終の答え)"])
    rejected("## 書く形\n" + GOOD, "指示文の混入", ["書く形"])
    copied = C[0]["text"] + "\n\n" + C[1]["text"] + "\n\n問: 給水ポンプの余裕率はいくつか。\n答え: 12.5 % である。"
    rejected(copied, "原文の丸写し")
    again = "給水ポンプの余裕率は設計の段階で必ず確かめておく必要がある。"
    rejected(GOOD.replace("点検を行う場所は", again * 3 + "点検を行う場所は"), "同じ文の繰り返し")
    rejected(GOOD + "\n" + "、".join(["余裕率の確認"] * 300), "同じ文の繰り返し")
    accepted(GOOD.replace("点検を行う場所は", again * 2 + "点検を行う場所は"))      # 2 回 (答えで言い直す程度) は通す


def test_length_cap():
    assert J.MAX_CHARS * 0.68 <= 2046, "1 字 0.68 トークンでも 2,048 トークンの系列に収まる字数にする"
    old = J.MAX_CHARS
    try:
        J.MAX_CHARS = len(GOOD)
        accepted(GOOD)
        J.MAX_CHARS = len(GOOD) - 1
        rejected(GOOD, "長すぎる", [f"{len(GOOD):,} 字"])
    finally:
        J.MAX_CHARS = old


def long_text(n_chars=3200, seed=3):
    """GOOD に、ほかの検査に当たらない文 (ひらがなの無作為の並び) を足して n_chars 字を超える長さにした文章。"""
    rnd, kana, out = random.Random(seed), "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん", GOOD
    while len(out) <= n_chars:
        out += "\n" + "".join(rnd.choice(kana) for _ in range(40)) + "。"
    return out


def test_length_by_tokens():
    """トークン数を数える関数を渡すと、長さは字数ではなくトークン数 (上限 2,046 = 2,048 から BOS と EOS を除く) で判定する。"""
    assert J.MAX_ROW_TOKENS == 2046
    text = long_text()
    assert len(text) > J.MAX_CHARS
    rejected(text, "長すぎる", [f"{len(text):,} 字"])                     # 渡さなければ、従来どおり字数で判定する
    seen = []

    def counter(n):
        def count(s):
            seen.append(s)
            return n
        return count

    for n, ok in ((1000, True), (2046, True), (2047, False), (12345, False)):
        seen.clear()
        t, note, extra = J.check_output(C, PATH, text, count_tokens=counter(n))
        if ok:
            assert t is not None, (n, note, extra)                       # 3,000 字を超えても、2,046 トークン以下なら採用する
        else:
            assert t is None and note == "長すぎる" and extra == [f"{n:,} トークン"], (n, note, extra)
        assert seen == [text], "数えるのは、検査を通った採用テキストである"
    seen.clear()
    t, note, _ = J.check_output(C, PATH, "承知しました。\n" + text, count_tokens=counter(2046))
    assert t == text and note == "前置き除去" and seen == [text], "数えるのは、前置きを除いた本文である"
    # 字数が上限以下でも、トークン数が上限を超えれば不採用にする。ほかの検査の理由が先に出るのは変わらない
    rejected_t = J.check_output(C, PATH, GOOD, count_tokens=lambda s: 2047)
    assert rejected_t[:2] == (None, "長すぎる") and rejected_t[2] == ["2,047 トークン"], rejected_t
    assert J.check_output(C, PATH, GOOD.replace("12.5", "15.0"), count_tokens=lambda s: 9999)[1] == "原文に無い数値"
    assert J.check_output(C, PATH, GOOD, count_tokens=len)[0] is not None


def test_usage_example_uses_limited_container():
    """使い方の例は、メモリの上限・ネットワークなし・自分の利用者・読み取り専用のマウントのコンテナで動かす形にする。"""
    want = ('docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" '
            '-w "$PWD" cpt-pipeline-augment:dev python3 scripts/augment/test_sog_checks.py')
    assert want in " ".join(__doc__.replace("\\\n", " ").split()), __doc__


def test_order_and_cc():
    # 既存の検査の理由は変えない (先に当たるものが先に出る)
    rejected(GOOD.replace("12.5", "15.0"), "原文に無い数値", ["15"])
    rejected("<think>x</think>" + GOOD.replace("12.5", "15.0"), "思考の区切りが残る")
    # 対比 (CC) は問いと答えが無くてもよい。新しい検査は同じように当たる
    cc = dict(PATH, type="cc")
    accepted(GOOD.split("\n\n問")[0], cc)
    rejected(GOOD.split("\n\n問")[0].replace("AB-102 の 2 は", "AB-102 の 9 は"), "原文に無い節番号", ["AB-102 の 9"], cc)


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); n += 1
            print(f"OK {name}")
    print(f"{n} 件の試験が通った")
