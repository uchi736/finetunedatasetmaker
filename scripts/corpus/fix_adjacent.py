#!/usr/bin/env python3
"""隣接コーパス (corpus_v4_clean.jsonl) の見出しの行と文字化けを直し、corpus_v5_clean.jsonl を書く。

直すもの (2026-11-22、学習データの実物を見て見つかった点):
  1. 題名の文字化け   技報の一部で、PDF から取った題名が読めない文字になっている。同じ文書の最初の見出しに
                      正しい題名が残っているので、それを題名にする。
  2. 式の文字化け     式の部分が外字 (私用領域の文字) になっている行を除く。
  3. 見出しのずれ     法令の末尾の別表・様式や、後ろの条が、前の見出しを引き継いでいる。チャンクの頭にある
                      印 (別表第N・様式第N・附則・第N条・第N条関係) で見出しを付け直す。印の無い続きのチャンクは、
                      直前のチャンクで最後に現れた印を引き継ぐ。
  4. 中身の無いチャンク 様式の名前の一覧だけ、数字の羅列だけのチャンクを除く。
元のファイルは変えない。変えた内容は <出力>.report.json に残す。
"""
import argparse, json, re
from collections import Counter, defaultdict

KN = "〇一二三四五六七八九十百千0-9０-９"
MARK = re.compile(
    rf"(?:^|(?<=。))[ 　]*(?:\d{{1,3}}[ 　]*)?("
    rf"別表第[{KN}]+(?:の[{KN}]+)*(?:[ 　]*[（(][^）)\n]{{1,40}}[）)])?"
    rf"|様式第[{KN}]+(?:の[{KN}]+)*(?:号)?(?:[ 　]*[（(][^）)\n]{{1,40}}[）)])?"
    rf"|別図第[{KN}]+(?:[ 　]*[（(][^）)\n]{{1,40}}[）)])?"
    rf"|附[ 　]*則(?=[\n（(]|$)"
    rf"|第[{KN}]+条(?:の[{KN}]+)*関係(?![）)、及])(?:[（(][^）)\n]{{1,40}}[）)])?"
    rf"|第[〇一二三四五六七八九十百千]+条(?:の[〇一二三四五六七八九十]+)*(?:[（(][^）)\n]{{1,40}}[）)])?(?=\n|$)"
    rf")", re.M)


def odd_ratio(t: str) -> float:
    n = o = 0
    for ch in t:
        if ch.isspace(): continue
        n += 1; c = ord(ch)
        ok = (c < 0x250 or 0x370 <= c < 0x400 or 0x2000 <= c < 0x2BFF or 0x2E80 <= c < 0x2FDF or 0x3000 <= c < 0x30FF
              or 0x3200 <= c < 0x33FF or 0x3400 <= c < 0x4DBF or 0x4E00 <= c < 0x9FFF or 0xF900 <= c < 0xFAFF or 0xFF00 <= c < 0xFFEF)
        o += not ok
    return o / max(n, 1)


def split_crumb(text: str) -> tuple[str, str]:
    if text.startswith("[") and "]\n" in text:
        head, body = text.split("\n", 1)
        return head[1:-1], body
    return "", text


def is_form_list(body: str) -> bool:
    """様式の名前の一覧だけのチャンク (「様式第１（第３条の５関係）様式第１の２（…関係）…」)"""
    hits = re.findall(rf"様式第[{KN}]+(?:の[{KN}]+)*(?:号)?(?:[（(][^）)\n]{{0,40}}[）)])?(?:削除)?", body)
    return len(hits) >= 8 and sum(map(len, hits)) / max(len(re.sub(r"\s", "", body)), 1) >= 0.6


def is_number_run(body: str) -> bool:
    """数字の羅列だけのチャンク (表の数値が区切り無しで並んだもの)"""
    t = re.sub(r"\s", "", body)
    if len(t) < 80: return False
    num = sum(ch.isdigit() or ch in "-－.．/" for ch in t)
    ja = sum("぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" for ch in t)
    return num / len(t) >= 0.6 and ja / len(t) < 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/output/domain_cpt_corpus/corpus_v4_clean.jsonl")
    ap.add_argument("--out", default="data/output/domain_cpt_corpus/corpus_v5_clean.jsonl")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    rep = Counter(); examples = defaultdict(list)

    # 1. 題名の文字化け: 文書の最初のチャンクの 2 つ目の見出しを題名にする
    first = {}
    for r in rows:
        first.setdefault(r["doc"], r)
    retitle = {}
    for doc, r in first.items():
        if odd_ratio(r.get("title") or "") >= 0.10:
            parts = (r.get("section") or "").split(" > ")
            cand = parts[1].strip() if len(parts) > 1 else ""
            retitle[doc] = cand if cand and odd_ratio(cand) < 0.02 and len(cand) >= 4 else ""
    for r in rows:
        if r["doc"] in retitle:
            new = retitle[r["doc"]]
            crumb, body = split_crumb(r["text"])
            rest = (r.get("section") or "").split(" > ")[1:]
            if new and rest and rest[0].strip() == new:
                rest = rest[1:]                                   # 題名と同じ見出しは重ねない
            sec = " > ".join([x for x in [new or "自社技報"] + rest if x])
            r["title_orig"], r["title"], r["section"] = r["title"], new, sec
            r["text"] = f"[{sec}]\n{body}"
            rep["題名を付け直したチャンク"] += 1
    rep["題名を付け直した文書"] = len(retitle); rep["題名が取れず「自社技報」とした文書"] = sum(not v for v in retitle.values())
    examples["題名"] = [(d[:12], t) for d, t in list(retitle.items())[:30]]

    # 2. 式の文字化けの行を除く
    for r in rows:
        crumb, body = split_crumb(r["text"])
        lines = body.split("\n")
        keep = [l for l in lines if not (any(0xE000 <= ord(c) < 0xF900 for c in l) or (len(l.strip()) >= 4 and odd_ratio(l) >= 0.3))]
        if len(keep) != len(lines):
            rep["文字化けの行を除いたチャンク"] += 1; rep["除いた文字化けの行"] += len(lines) - len(keep)
            r["text"] = (f"[{crumb}]\n" if crumb else "") + re.sub(r"\n{3,}", "\n\n", "\n".join(keep))

    # 3. 見出しのずれ (法令・通達だけ)。同じ文書・同じ見出しが続くあいだ、最後に現れた印を引き継ぐ
    carry, prev_key = None, None
    for r in rows:
        if not str(r.get("source", "")).startswith("regulation"):
            carry, prev_key = None, None; continue
        key = (r["doc"], r.get("section_orig") or r["section"])
        if key != prev_key:
            carry, prev_key = None, key
        crumb, body = split_crumb(r["text"])
        ms = list(MARK.finditer(body))
        head_mark = ms[0].group(1).strip() if ms and ms[0].start(1) <= 40 else None    # チャンクの頭にある印
        label = head_mark or carry
        last = crumb.split(" > ")[-1].strip()
        norm = lambda s: re.sub(r"[\s　]", "", s or "")
        if label and norm(label) not in norm(crumb) and norm(last) not in norm(label):
            title = r.get("title") or crumb.split(" > ")[0]
            keep_fu = "附則" in crumb and re.match(r"第[〇一二三四五六七八九十百千]+条", label)   # 附則の中の条は「附則 > 第N条」
            sec = " > ".join([title] + (["附則"] if keep_fu else []) + [re.sub(r"[ 　]+", " ", label)])
            if len(examples["見出し"]) < 400:
                examples["見出し"].append((r["doc"], crumb, sec, body[:70].replace("\n", "/")))
            r["section_orig"], r["section"] = r["section"], sec
            r["text"] = f"[{sec}]\n{body}"
            rep["見出しを付け直したチャンク"] += 1
        if ms:
            carry = ms[-1].group(1).strip()

    # 4. 中身の無いチャンクを除く
    out = []
    for r in rows:
        crumb, body = split_crumb(r["text"])
        why = ("様式の名前の一覧" if is_form_list(body) else "数字の羅列" if is_number_run(body)
               else "本文が短い" if len(body.strip()) < 40 else None)
        if why:
            rep[f"除いたチャンク ({why})"] += 1
            if len(examples["除外"]) < 60: examples["除外"].append((r["doc"], why, body[:60].replace("\n", "/")))
            continue
        out.append(r)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep["入力のチャンク"] = len(rows); rep["出力のチャンク"] = len(out)
    json.dump({"counts": dict(rep), "examples": examples}, open(a.out + ".report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in sorted(rep.items()):
        print(f"{k}: {v:,}")


if __name__ == "__main__":
    main()
