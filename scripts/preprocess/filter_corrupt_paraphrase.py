# -*- coding: utf-8 -*-
"""言い換え(paraphrase)の事実改変を検出して除去する。

監査で、法令条文の言い換えに致命的な事実改変が実在することが判明した:
  - src_idx=874: 「最も小さい値以下としなければならない」→「最小の値を下回ってはならない」(≦が≧に反転)
  -            : 「千時間当たり0.01%のクリープ歪み」→「1時間あたり」(1000倍の誤り)
  - src_idx=876: 溶接継手効率「0.2以上0.95」→「0.01以上0.85」+ 存在しない数値を捏造
言い換えはコーパスの約39%を占めるため、安全基準の不等号反転を学習させる最悪の失敗モードになる。

3つのゲートで判定（すべて機械的・LLM不要）:
  G1 数値: 原文の数値集合が言い換えの数値集合を包含するか（漢数字を正規化して比較）
  G2 不等号: 「以上/以下/未満/超え/下回/上回」の出現バランスが原文と±1以内か
  G3 規範: 「しなければならない/してはならない/することができる」の各カウントが一致するか

使い方:
  python scripts/preprocess/filter_corrupt_paraphrase.py            # 判定のみ(レポート)
  python scripts/preprocess/filter_corrupt_paraphrase.py --apply    # 汚染レコードを除去して出力
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "output" / "domain_cpt_corpus" / "augmented.jsonl"

KANJI = {"〇": "0", "一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
         "六": "6", "七": "7", "八": "8", "九": "9", "・": "."}
SCALE = [("千", 1000), ("百", 100), ("十", 10)]
INEQ = ["以上", "以下", "未満", "超え", "下回", "上回"]
NORM = ["しなければならない", "してはならない", "することができる"]


def _parse_kanji(tok: str) -> str | None:
    """漢数字トークンを算用数字文字列へ。十/百/千を正しく合成する。

    「百六十」→160、「千八百」→1800、「三十五」→35、「〇・〇一」→0.01
    （旧実装はスケール語を合成せず 百六十→[100,6] と誤分解し、言い換え側の
      「160」を"捏造"と誤判定していた）
    """
    if "・" in tok and not any(c in tok for c in "十百千"):
        a, _, b = tok.partition("・")
        ia = "".join(KANJI.get(c, "") for c in a)
        ib = "".join(KANJI.get(c, "") for c in b)
        if not (ia or ib):
            return None
        v = f"{ia or '0'}.{ib}" if ib else (ia or None)
        return v.rstrip(".") if v else None
    if any(c in tok for c in "十百千"):
        val, cur = 0, None
        for c in tok:
            if c in KANJI and c != "・":
                cur = int(KANJI[c])
            elif c == "十":
                val += (cur if cur is not None else 1) * 10; cur = None
            elif c == "百":
                val += (cur if cur is not None else 1) * 100; cur = None
            elif c == "千":
                val += (cur if cur is not None else 1) * 1000; cur = None
        if cur is not None:
            val += cur
        return str(val) if val else None
    s = "".join(KANJI.get(c, "") for c in tok)
    return (s.lstrip("0") or "0") if s else None


def kanji_nums(t: str) -> list[str]:
    """漢数字表記の数値を算用数字文字列に正規化して列挙。"""
    out = []
    for m in re.finditer(r"[〇一二三四五六七八九十百千・]{1,14}", t):
        v = _parse_kanji(m.group(0))
        if v:
            out.append(v)
    return out


def canon(s: str) -> str | None:
    """数値を正規形に揃える。'0.1'/'.1'/'0.10' → '0.1'、'160' → '160'。

    以前は lstrip('0') で正規化しており '0.1' が '.1' になって
    漢数字由来の '0.1' と一致せず、大量の偽陽性(桁違い)を生んでいた。
    """
    try:
        return f"{float(s):g}"
    except Exception:
        return None


def arabic_nums(t: str) -> list[str]:
    out = []
    for m in re.finditer(r"\d+(?:\.\d+)?", t.replace(",", "")):
        c = canon(m.group(0))
        if c is not None:
            out.append(c)
    return out


def num_multiset(t: str) -> Counter:
    vals = arabic_nums(t) + [c for c in (canon(x) for x in kanji_nums(t)) if c is not None]
    return Counter(vals)


def ineq_count(t: str, w: str) -> int:
    """不等号としての出現数。「以下の各号」「以上のとおり」等の"次に挙げる"用法を除外する。

    日本語法令文では「以下」が (a)〜以下=at most と (b)以下の=the following の
    двух意味を持つため、(b)を数えると言い換えの正当な語選択を誤検出する。
    """
    n = t.count(w)
    if w in ("以下", "以上"):
        n -= len(re.findall(w + r"(?=[のにと、。]|のとおり)", t))
    return max(n, 0)


def judge(orig: str, para: str) -> tuple[list[str], list[str]]:
    """(Tier A=確実に危険, Tier B=疑い) の違反理由を返す。"""
    hard, soft = [], []

    # --- Tier A1: 規範の反転（以下/以上 が消えて 下回/上回 に化ける）---
    for w, opp in (("以下", "下回"), ("以上", "上回")):
        if ineq_count(orig, w) > 0 and ineq_count(para, w) == 0 and (opp in para or ("下回" if w == "以上" else "上回") in para):
            hard.append(f"規範の反転:「{w}」が消えて「下回/上回」に置換")

    # --- Tier A2: 数値の捏造・桁違い ---
    no, np_ = num_multiset(orig), num_multiset(para)
    invented = {k: c for k, c in np_.items() if c > no.get(k, 0)}
    # 1桁の 0/1 は連番・箇条番号などノイズが多いので除外
    invented = {k: c for k, c in invented.items() if len(k) >= 2 or k not in ("0", "1")}
    if invented:
        keys = list(invented)
        # 原文の数値を10^n倍/除したものが混入＝桁違い（例: 千時間→1時間）
        scaled = [k for k in keys if any(
            abs(float(k) * (10 ** p) - float(o)) < 1e-9
            for o in no for p in (-3, -2, -1, 1, 2, 3) if _num(o) and _num(k))]
        if scaled:
            hard.append(f"数値の桁違い:{scaled[:4]}")
        else:
            hard.append(f"数値の捏造:{keys[:5]}")

    # --- Tier B: 疑い（正当な言い換えでも起きうる）---
    for w in INEQ:
        d = ineq_count(para, w) - ineq_count(orig, w)
        if abs(d) > 1:
            soft.append(f"不等号「{w}」{d:+d}")
    for w in NORM:
        if orig.count(w) != para.count(w):
            soft.append(f"規範表現「{w}」{orig.count(w)}→{para.count(w)}")
    return hard, soft


def _num(s: str):
    try:
        float(s); return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="汚染レコードを除去して出力を書き換える")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    by: dict[int, dict] = {}
    for r in recs:
        by.setdefault(r["src_idx"], {})[r["kind"]] = r
    bad_idx: dict[int, list[str]] = {}   # Tier A = 除去対象
    soft_idx: dict[int, list[str]] = {}  # Tier B = 疑い
    by_src = Counter()
    checked = 0
    for idx, g in by.items():
        if "paraphrase" not in g or "original" not in g:
            continue
        checked += 1
        hard, soft = judge(g["original"]["text"], g["paraphrase"]["text"])
        if hard:
            bad_idx[idx] = hard
            by_src[g["paraphrase"].get("source", "?")] += 1
        elif soft:
            soft_idx[idx] = soft

    print(f"検査した言い換え: {checked:,}件")
    print(f"■ Tier A（確実に危険＝除去対象）: {len(bad_idx):,}件 ({len(bad_idx)/max(checked,1)*100:.1f}%)")
    print(f"    source別: {dict(by_src)}")
    rc = Counter(r.split(":")[0] for rs in bad_idx.values() for r in rs)
    print(f"    内訳: {dict(rc.most_common())}")
    print(f"■ Tier B（疑い＝保留）: {len(soft_idx):,}件 ({len(soft_idx)/max(checked,1)*100:.1f}%)")
    print("\n--- Tier A の例(6件) ---")
    for idx, rs in list(bad_idx.items())[:6]:
        print(f"  src_idx={idx} [{by[idx]['paraphrase'].get('source')}] {rs[:2]}")

    if args.apply:
        out = SRC.with_name("augmented_filtered.jsonl")
        kept = 0
        with open(out, "w", encoding="utf-8") as f:
            for r in recs:
                if r["kind"] == "paraphrase" and r["src_idx"] in bad_idx:
                    continue
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                kept += 1
        rep = SRC.with_name("_paraphrase_corruption.json")
        json.dump({str(k): v for k, v in bad_idx.items()}, open(rep, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        print(f"\n除去後: {kept:,}件 → {out.name} (元{len(recs):,}件)")
        print(f"判定ログ: {rep.name}")


if __name__ == "__main__":
    main()
