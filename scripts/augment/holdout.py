#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""評価用のデータを学習データから外すための共通部品 (2026-12-23)。標準ライブラリだけで動き、LLM は呼ばない。

評価用の除外文書の一覧の読み方と、評価用のチャンク・評価の設問との重なりの判定を 1 か所にまとめる。
SoG の参照関係の抽出、学習コーパスの組み立て、学習の開始前の確認から使う。

  read_doc_list(path)              評価用の除外文書の一覧を読み、文書 ID を一覧の順に返す
  match_docs(ids, docs)            一覧の ID を、コーパスにあるもの (集合) と無いもの (一覧の順) に分ける
  load_eval_texts(path)            評価用のチャンク (jsonl の text) を読む
  load_eval_questions(path)        評価の設問 (jsonl の question、無ければ query・text) を読む
  norm(text)                       照合用の正規形 (NFKC。空白と # を除く)
  overlap(texts, eval_texts)       評価用のチャンクと本文が重なる文章の番号と、その理由
  question_overlap(texts, eval_q)  文章の中の問い (「問:」「Q:」の行) と評価の設問の類似 (文字 n-gram の Jaccard)

  docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" \\
      cpt-pipeline-augment:dev python3 scripts/augment/holdout.py check --texts train.jsonl --eval eval.jsonl \\
      [--questions eval_qa.jsonl] [--json]
      重なりの件数を表示する。終了コードは、重なりが無ければ 0、あれば 1、入力を読めなければ 2。
      リポジトリの直下で実行する。リポジトリの外のファイルは -v "<置き場>:<置き場>:ro" を足して、同じパスで読み取り専用で見せる
      (大きな学習データも 1 行ずつ読む。SPA の 8.8 万行・182 MB で最大 164 MB だった)

除外一覧の書き方 (read_doc_list):
  - UTF-8 (BOM 付きも可)。1 行に 1 文書が基本で、空白・「,」・「、」で区切って 1 行に複数書いてもよい
  - 空行と、先頭 (空白の後) が # の行は読み飛ばす。空白に続く # から行末までは注記として除く
  - docs にコーパスの文書 ID を渡すと、行全体 (注記を除いた後) が文書 ID と一致する行は区切らずに 1 文書とする
    (文書 ID が空白や「,」を含むコーパスがあるため)

重なりの判定 (overlap): 両方の先頭のパンくずの行 ([文書 > 節]) を除いて norm で正規化し、20 字の並び (1 字ずつずらした
すべての位置) で照らす。次のどれかに当たれば、評価用のチャンクと重なる文章とする。
  share    文章の並び (重複を除く) の min_share (既定 0.5) 以上が、評価用の本文にある
  span     評価用のチャンク 1 つと、min_span 字 (既定 50) 以上続けて同じ部分を持つ
  contain  評価用のチャンク 1 つについて、その並び (重複を除く) の min_contain (既定 0.3) 以上を含む
share だけでは、分割が違うと外れない (評価用のチャンクが大きいチャンクの一部に入る、2 つのチャンクに分かれて入る)。
span と contain はこれを拾う (2026-12-23 の点検: 隣接の層で、share だけでは評価用チャンクの本文の 98% が学習データに残るものがあった)。
20 字より短い共通部分は数えない。罫線や同じ字の繰り返し (異なる字が 5 字未満の並び) も照合に使わない。
並びを重複を除いて数えるので、同じ定型句や長い用語を繰り返すだけの文章は、割合が大きくならない。
索引は評価用の本文の字数に比例する (100 チャンク・各 1,000 字で 10 万件)。文章は評価用のチャンクとの組ではなく、
並びの索引を引いて照らすので、1 万件でも数秒で終わる。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

__all__ = ["SHINGLE", "read_doc_list", "match_docs", "load_eval_texts", "load_eval_questions", "norm", "body", "overlap",
           "questions", "question_overlap"]

SHINGLE = 20        # 照合に使う並びの字数 (正規化した後)。これより短い共通部分は数えない
_MIN_DISTINCT = 5   # 異なる字がこれより少ない並び (罫線・同じ字の繰り返し) は照合に使わない
_MAX_OCC = 64       # 評価用の本文に同じ並びが多く出るとき、位置を覚える数の上限 (定型句で照合が遅くならないように)

_COMMENT = re.compile(r"\s+[#＃].*$")      # 行末の注記 (空白に続く # から行末まで)
_SEP = re.compile(r"[\s,，、]+")            # 1 行に複数の ID を書くときの区切り
_SPACE = re.compile(r"[\s#]+")              # 照合で無視する字 (空白・改行と、Markdown の見出しの #)
_QUESTION = re.compile(r"\s*(?:問|Q)\s*:")   # 問いの行の先頭 (NFKC の後。全角の「：」「Ｑ」は半角になる)


# ---------------------------------------------------------------- 評価用の除外文書の一覧
def read_doc_list(path, docs=None) -> list[str]:
    """評価用の除外文書の一覧を読み、文書 ID を一覧の順に返す (重複は除く)。
    1 行に 1 文書。空白・「,」・「、」で区切って 1 行に複数書いてもよい。空行と先頭 (空白の後) が # の行は読み飛ばし、
    空白に続く # から行末までは注記として除く。
    ファイルが無い・読めないときは OSError、UTF-8 でないときは UnicodeDecodeError をそのまま上げる (空の一覧にはしない)。
    空のリストを返すのは、ファイルに ID が 1 つも無いときだけ。
    docs (コーパスの文書 ID) を渡すと、行全体 (注記を除いた後) が文書 ID と一致する行は区切らずに 1 文書とする。"""
    if not path:
        raise FileNotFoundError("評価用の除外文書の一覧のパスが空である。")
    known = set(docs) if docs is not None else frozenset()
    out: dict[str, None] = {}
    for line in Path(path).read_bytes().decode("utf-8-sig").splitlines():
        s = line.strip()
        if not s or s[0] in "#＃":
            continue
        if s not in known:
            s = _COMMENT.sub("", s).strip()
        if s in known:
            out.setdefault(s)
            continue
        for x in _SEP.split(s):
            if x:
                out.setdefault(x)
    return list(out)


def match_docs(ids, docs) -> tuple[set[str], list[str]]:
    """一覧の ID をコーパスの文書 ID (docs) と照らす (完全一致)。返すのは (コーパスにある ID の集合, 無い ID の一覧の順)。"""
    known = docs if isinstance(docs, (set, frozenset, dict)) else set(docs)
    matched: set[str] = set()
    unknown: dict[str, None] = {}
    for x in ids:
        if x in known:
            matched.add(x)
        else:
            unknown.setdefault(x)
    return matched, list(unknown)


# ---------------------------------------------------------------- 評価用のチャンク
def _rows(path, keys: tuple[str, ...]) -> list[tuple[int, str | None]]:
    """jsonl の空でない行の (行番号, 本文)。本文は keys のうち最初にある空でない値で、無ければ None。
    壊れた行は行番号を付けて ValueError、ファイルが無ければ OSError。"""
    name = Path(path).name
    out = []
    # 1 行ずつ読む (大きい学習データでも全体を 2 重に持たない)。行の区切りは改行だけ (JSON の文字列の中の U+2028 などで分けない)
    with open(path, "rb") as fh:
        for n, raw in enumerate(fh, 1):
            try:
                line = raw.decode("utf-8-sig" if n == 1 else "utf-8")
            except UnicodeDecodeError:
                raise ValueError(f"{name} の {n} 行目を UTF-8 として読み込めない。") from None
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                raise ValueError(f"{name} の {n} 行目を JSON として読み込めない。") from None
            if not isinstance(r, dict):
                raise ValueError(f"{name} の {n} 行目が JSON のオブジェクトではない。")
            text = None
            for k in keys:
                v = r.get(k)
                if v is None or (isinstance(v, str) and not v.strip()):
                    continue
                if not isinstance(v, str):
                    raise ValueError(f"{name} の {n} 行目の {k} が文字列ではない。")
                text = v
                break
            out.append((n, text))
    return out


def load_eval_texts(path) -> list[str]:
    """評価用のチャンク (1 行 1 チャンクの jsonl。本文は text、無ければ content) の本文をファイルの順に返す。
    空行と本文の無い行は飛ばす。壊れた行は行番号を付けて ValueError、本文が 1 つも無ければ ValueError、ファイルが無ければ OSError。"""
    texts = [t for _, t in _rows(path, ("text", "content")) if t is not None]
    if not texts:
        raise ValueError(f"評価用のチャンクの一覧 {Path(path).name} に本文 (text) がない。")
    return texts


def load_eval_questions(path) -> list[str]:
    """評価の設問 (1 行 1 問の jsonl。設問は question、無ければ query、text) をファイルの順に返す。
    空行と設問の無い行は飛ばす。壊れた行は行番号を付けて ValueError、設問が 1 つも無ければ ValueError、ファイルが無ければ OSError。
    設問の先頭の「問:」「Q:」は残す (question_overlap が除いて比べる)。"""
    qs = [t for _, t in _rows(path, ("question", "query", "text")) if t is not None]
    if not qs:
        raise ValueError(f"評価の設問の一覧 {Path(path).name} に設問 (question・query・text) がない。")
    return qs


# ---------------------------------------------------------------- 本文の重なり
def norm(text) -> str:
    """照合用の正規形。NFKC で全角・半角をそろえ、空白 (改行・全角の空白を含む) と # を除く。"""
    return _SPACE.sub("", unicodedata.normalize("NFKC", "" if text is None else str(text)))


def body(text) -> str:
    """先頭のパンくずの行 ([文書 > 節]) を除いた本文。パンくずは同じ節のチャンクに共通なので照合に使わない。
    チャンク (dict) を渡すと、その text (無ければ content) を使う。"""
    if isinstance(text, dict):
        text = text.get("text") or text.get("content")
    t = "" if text is None else str(text)
    if t.startswith("["):
        head, sep, rest = t.partition("\n")
        if sep and head.rstrip().endswith("]") and len(head) <= 300:
            return rest
    return t


def _index(eval_texts) -> tuple[list[int], dict[str, list[tuple[int, int]]]]:
    """評価用の本文の 20 字の並び → 出現 (評価用のチャンクの番号, 正規化した本文の中の位置) の索引と、
    評価用のチャンクごとの並びの数 (重複を除く)。"""
    occ: dict[str, list[tuple[int, int]]] = {}
    size: list[int] = []
    for j, t in enumerate(eval_texts):
        e, own = norm(body(t)), set()
        for p in range(len(e) - SHINGLE + 1):
            g = e[p:p + SHINGLE]
            lst = occ.get(g)
            if lst is None:
                if len(set(g)) < _MIN_DISTINCT:
                    continue
                occ[g] = lst = []
            if len(lst) < _MAX_OCC:
                lst.append((j, p))
            own.add(g)
        size.append(len(own))
    return size, occ


def _measure(t: str, occ: dict) -> tuple[float, dict[int, int], dict[int, int]] | None:
    """正規化した文章 t を索引 occ と照らす。評価用の本文と同じ並びが 1 つも無ければ None。返すのは
    (t の並び (重複を除く) のうち評価用の本文にあるものの割合, {j: t にある評価用のチャンク j の並びの数 (重複を除く)},
     {j: j と続けて同じ部分の最長の字数})。"""
    K = SHINGLE
    grams = [t[x:x + K] for x in range(len(t) - K + 1)]
    if not grams or occ.keys().isdisjoint(grams):
        return None
    seen: set[str] = set()
    have: dict[int, int] = defaultdict(int)
    run: dict[tuple[int, int], tuple[int, int]] = {}   # (j, 位置の差) → (最後に一致した t の位置, 続いた並びの数)
    best: dict[int, int] = {}                          # j → 同じ位置の差で続いた並びの数の最大
    for x, g in enumerate(grams):
        lst = occ.get(g)
        if lst is None:
            continue
        for j, p in lst:
            key = (j, p - x)
            r = run.get(key)
            n = r[1] + 1 if r is not None and r[0] == x - 1 else 1
            run[key] = (x, n)
            if n > best.get(j, 0):
                best[j] = n
        if g not in seen:
            seen.add(g)
            for j in ((lst[0][0],) if len(lst) == 1 else {j for j, _ in lst}):
                have[j] += 1
    return len(seen) / len(set(grams)), dict(have), {j: n + K - 1 for j, n in best.items()}


def _best(d: dict[int, float]) -> int:
    """値が最大の番号 (同じなら小さい番号)。"""
    return max(d, key=lambda j: (d[j], -j))


def overlap(texts, eval_texts, *, min_span: int | None = 50, min_share: float | None = 0.5,
            min_contain: float | None = 0.3) -> dict[int, dict]:
    """評価用のチャンク (eval_texts) と本文が重なる文章 (texts) の番号と、その理由。
    返すのは {文章の番号: {"eval": 評価用のチャンクの番号, "reason": "share" | "span" | "contain", "value": 値}}。
    判定は share → span → contain の順で、最初に当たったものを返す。value は、share が文章の並びのうち評価用の本文 (全部の
    チャンクを合わせたもの) にある割合、span が続けて同じ部分の字数、contain が評価用のチャンクの並びのうち文章にある割合。
    eval は、その値が最も大きい評価用のチャンク (share では文章と同じ並びが最も多いもの。同じなら小さい番号)。
    min_span・min_share・min_contain に None を渡すと、その判定を使わない。
    texts と eval_texts は文字列の並び (チャンクの dict でもよい。text の欄を使う)。評価用のチャンクの番号は eval_texts の中の位置。
    正規化した後に 20 字未満の文章と評価用の本文は照らさない。評価用のチャンクがあるのに照合に使える本文が 1 つも無いときは
    ValueError (評価用のデータを取り違えたまま、黙って何も外さないことを防ぐ)。eval_texts が空なら空の結果を返す。"""
    if min_span is not None and (isinstance(min_span, bool) or int(min_span) != min_span or min_span < SHINGLE):
        raise ValueError(f"続けて同じ部分の字数 (min_span) は {SHINGLE} 以上の整数で指定する。")
    for name, v in (("min_share", min_share), ("min_contain", min_contain)):
        if v is not None and not 0 < v <= 1:
            raise ValueError(f"割合 ({name}) は 0 より大きく 1 以下で指定する。")
    if min_span is None and min_share is None and min_contain is None:
        raise ValueError("重なりの判定が 1 つも指定されていない。")
    size, occ = _index(eval_texts)
    out: dict[int, dict] = {}
    if not occ:
        if size:
            raise ValueError(f"評価用のチャンクの本文が短く (正規化した後に {SHINGLE} 字未満)、照合に使えない。")
        return out
    for i, text in enumerate(texts):
        m = _measure(norm(body(text)), occ)
        if m is None:
            continue
        share, have, span = m
        if min_share is not None and share >= min_share:
            out[i] = {"eval": _best(have), "reason": "share", "value": share}
            continue
        if min_span is not None:
            j = _best(span)
            if span[j] >= min_span:
                out[i] = {"eval": j, "reason": "span", "value": float(span[j])}
                continue
        if min_contain is not None:
            frac = {j: n / size[j] for j, n in have.items()}
            j = _best(frac)
            if frac[j] >= min_contain:
                out[i] = {"eval": j, "reason": "contain", "value": frac[j]}
    return out


# ---------------------------------------------------------------- 問いの類似
def questions(text) -> list[str]:
    """文章の中の問いの行 (先頭 (空白の後) が「問:」「問：」「Q:」) の、問いの部分 (NFKC の後)。"""
    out = []
    for line in ("" if text is None else str(text)).split("\n"):
        s = line.lstrip()
        if not s or s[0] not in "問QＱ":
            continue
        s = unicodedata.normalize("NFKC", s)
        m = _QUESTION.match(s)
        if m and s[m.end():].strip():
            out.append(s[m.end():].strip())
    return out


def _grams(s: str, n: int) -> set[str]:
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def question_overlap(train_texts, eval_questions, *, threshold: float = 0.6, ngram: int = 3) -> list[tuple[int, int, float]]:
    """文章 (train_texts) の中の問いの行と、評価の設問 (eval_questions) を、正規化した字の n-gram の Jaccard で比べる。
    返すのは、値が threshold 以上の (文章の番号, 設問の番号, 値) の一覧 (番号の順)。1 つの文章に問いが複数あれば最大の値を使う。
    設問の先頭に「問:」「Q:」があれば除いて比べる。"""
    if not 0 < threshold <= 1:
        raise ValueError("類似の閾値 (threshold) は 0 より大きく 1 以下で指定する。")
    if isinstance(ngram, bool) or int(ngram) != ngram or ngram < 1:
        raise ValueError("n-gram の字数 (ngram) は 1 以上の整数で指定する。")
    ngram = int(ngram)
    EQ = []
    for q in eval_questions:
        s = unicodedata.normalize("NFKC", "" if q is None else str(q))
        m = _QUESTION.match(s)
        EQ.append(_grams(norm(s[m.end():] if m else s), ngram))
    freq = Counter(g for s in EQ for g in s)

    def prefix(s: set[str]) -> list[str]:
        # 接頭辞による絞り込み: 全体で同じ順 (評価の設問に少ない並びから) に並べたとき、Jaccard が threshold 以上の組は、
        # 両方の先頭の len - ceil(threshold * len) + 1 個に共通の並びを必ず持つ (共通の並びのうち最初のもの)
        k = len(s) - math.ceil(threshold * len(s) - 1e-9) + 1
        return sorted(s, key=lambda g: (freq.get(g, 0), g))[:k]

    index: dict[str, list[int]] = defaultdict(list)
    for j, s in enumerate(EQ):
        for g in prefix(s):
            index[g].append(j)
    best: dict[tuple[int, int], float] = {}
    for i, text in enumerate(train_texts):
        for q in questions(text):
            A = _grams(norm(q), ngram)
            if not A:
                continue
            cand = set()
            for g in prefix(A):
                cand.update(index.get(g, ()))
            for j in cand:
                inter = len(A & EQ[j])
                v = inter / (len(A) + len(EQ[j]) - inter)
                if v >= threshold and v > best.get((i, j), 0.0):
                    best[(i, j)] = v
    return [(i, j, v) for (i, j), v in sorted(best.items())]


# ---------------------------------------------------------------- コマンド
def _texts_of(path, keys: tuple[str, ...], what: str) -> tuple[list[int], list[str], int]:
    rows = _rows(path, keys)
    lines = [n for n, t in rows if t is not None]
    texts = [t for _, t in rows if t is not None]
    if not texts:
        raise ValueError(f"{what} {Path(path).name} に本文がない。")
    return lines, texts, len(rows) - len(texts)


def cmd_check(a) -> int:
    try:
        lines, texts, skipped = _texts_of(a.texts, ("text", "content"), "文章の一覧")
        e_src, e_texts = [], []
        for p in a.eval:
            ln, tx, _ = _texts_of(p, ("text", "content"), "評価用のチャンクの一覧")
            e_src += [(Path(p).name, n) for n in ln]
            e_texts += tx
        q_texts = load_eval_questions(a.questions) if a.questions else []
        hits = overlap(texts, e_texts, min_span=a.min_span, min_share=a.min_share, min_contain=a.min_contain)
        similar = question_overlap(texts, q_texts, threshold=a.threshold) if a.questions else []
    except OSError as exc:
        print(f"エラー: {exc.filename or ''} を読み込めない ({exc.strerror or exc})。", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    short = sum(1 for t in e_texts if len(norm(body(t))) < SHINGLE)
    reasons = Counter(h["reason"] for h in hits.values())
    n_q = sum(len(questions(t)) for t in texts) if a.questions else 0
    res = dict(texts=dict(path=a.texts, rows=len(texts), no_text=skipped),
               eval=dict(paths=a.eval, rows=len(e_texts), too_short=short),
               rule=dict(min_share=a.min_share, min_span=a.min_span, min_contain=a.min_contain, shingle=SHINGLE),
               overlap=dict(count=len(hits), by_reason={k: reasons.get(k, 0) for k in ("share", "span", "contain")},
                            eval_hit=len({h["eval"] for h in hits.values()}),
                            items=[dict(line=lines[i], eval_file=e_src[h["eval"]][0], eval_line=e_src[h["eval"]][1],
                                        reason=h["reason"], value=round(h["value"], 4)) for i, h in hits.items()]),
               questions=(dict(path=a.questions, rows=len(q_texts), lines=n_q, threshold=a.threshold, count=len({i for i, _, _ in similar}),
                               eval_hit=len({j for _, j, _ in similar}),
                               items=[dict(line=lines[i], question=j, score=round(v, 4)) for i, j, v in similar])
                          if a.questions else None))
    if a.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"文章: {len(texts):,} 件 ({Path(a.texts).name}。本文の無い行 {skipped:,} 件)")
        print(f"評価用のチャンク: {len(e_texts):,} 件 ({'、'.join(Path(p).name for p in a.eval)}。"
              f"短くて照らさないもの {short:,} 件)")
        print(f"評価用のチャンクと重なる文章: {len(hits):,} 件 (share {reasons['share']:,}・span {reasons['span']:,}・"
              f"contain {reasons['contain']:,})。重なりのある評価用のチャンク: {res['overlap']['eval_hit']:,} 件")
        if a.questions:
            q = res["questions"]
            print(f"問いの行: {n_q:,} 件。評価の設問: {len(q_texts):,} 件。似た問いを持つ文章: {q['count']:,} 件 "
                  f"(文字 3-gram の Jaccard {a.threshold:g} 以上)。似た問いのある設問: {q['eval_hit']:,} 件")
    return 1 if hits or similar else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="評価用のチャンク・評価の設問と、学習データの重なりを数える")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="重なりの件数を表示する (重なりが無ければ終了コード 0、あれば 1、入力を読めなければ 2)")
    p.add_argument("--texts", required=True, help="調べる文章の jsonl (text 列)")
    p.add_argument("--eval", required=True, action="append", help="評価用のチャンクの jsonl (text 列)。複数回指定できる")
    p.add_argument("--questions", default="", help="評価の設問の jsonl (question 列。無ければ query、text)")
    p.add_argument("--min-span", type=int, default=50, help="続けて同じ部分の字数の下限 (既定 50)")
    p.add_argument("--min-share", type=float, default=0.5, help="文章の側から見た割合の下限 (既定 0.5)")
    p.add_argument("--min-contain", type=float, default=0.3, help="評価用のチャンクの側から見た割合の下限 (既定 0.3)")
    p.add_argument("--threshold", type=float, default=0.6, help="問いの類似 (文字 3-gram の Jaccard) の下限 (既定 0.6)")
    p.add_argument("--json", action="store_true", help="結果を JSON で表示する (重なった行の番号を含む)")
    return cmd_check(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
