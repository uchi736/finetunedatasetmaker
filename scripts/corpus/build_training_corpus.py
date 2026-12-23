#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""学習コーパスの組み立て (2026-11-21)。

主 (知識を入れる対象)・隣接 (分野の文書)・リプレイ (一般のデータ) の 3 つの層を、設定ファイルの配分どおりに
トークン数で量をそろえて 1 つの学習データにする。配分・入力・乱数の種はすべて設定ファイルに書く。

  plan  : 何も書き出さない。層ごとの「目標・今あるもの・不足」と、不足を埋めるのに要る拡張の本数を表示する
  build : 選別 → 重複の除去 → 層ごとに系列長まで詰める → 全体を混ぜる → train.jsonl と manifest.json を書き出す

使い方 (ホストでも動く。正確なトークン数を使う場合は tokenizers の入ったコンテナで実行する):
  python3 scripts/corpus/build_training_corpus.py plan  --config configs/corpus/mix_200m.yaml
  python3 scripts/corpus/build_training_corpus.py build --config configs/corpus/mix_200m.yaml --out data/output/mix_200m_v0
  docker run --rm --memory=12g -v "$AI_STACK:$AI_STACK" -w "$PWD" cpt-pipeline-augment:dev \\
      python3 scripts/corpus/build_training_corpus.py build --config ... --out ...
  (リポジトリの直下で実行する。AI_STACK はリポジトリの 2 つ上の置き場で、コンテナにも同じパスで見せる: AI_STACK=$(cd ../.. && pwd))

設定ファイルの形は configs/corpus/mix_200m.yaml を参照。層の量の決め方 (budget) は次のどれか 1 つ:
  share: 0.10                   全体に対する割合
  multiplier_of_original: 100   その層の原文のトークン数の何倍か (原文を含む)。原文がまだ無いときは
                                assume_original_tokens で想定の量を書くと、計画 (plan) を立てられる
  tokens: 20000000              トークン数の指定
  remainder: true               残り全部 (1 つの層だけ)

選び方:
  - 原文は全部入れる (原文だけで量を超える場合は、乱数の種で決まる順に量まで入れる)
  - 拡張した文章は、残りの量を「元のチャンクごとに均等」に埋める (チャンクを一巡しながら 1 本ずつ取る)。
    kind_share で種類ごとの割合を指定できる (例: spa 0.9、sog 0.1)
  - 取り置き (exclude_docs) の文書の原文と、そこから作った拡張は入れない (拡張に docs の欄があれば、どれか 1 つでも取り置きなら外す)
  - 量が足りない層があると build は止まる (--allow-short で、あるだけ使って続行)
  - 系列長を超える長い文章は、行や文の切れ目で分けてから詰める (pack.split_long: false で止められる)
  - 原文は文書の順のまま詰める (pack.keep_doc_order: false で、混ぜて詰める前の動きに戻せる)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


# ---------- トークン数 ----------
class Counter_:
    """トークン数を数える。tokenizer.json があり tokenizers が入っていれば正確に、無ければ「字数 × 比」で見積もる"""

    def __init__(self, cfg: dict | None):
        cfg = cfg or {}
        self.ratio = float(cfg.get("ratio", 0.57))
        self.tok = None
        self.mode = f"見積り (1 字 {self.ratio} トークン)"
        f = cfg.get("file")
        if f and os.path.exists(os.path.expanduser(f)):
            try:
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(os.path.expanduser(f))
                self.mode = f"実測 ({f})"
            except ImportError:
                self.mode += " ※ tokenizers が無いため"
        elif f:
            self.mode += f" ※ {f} が無いため"

    def count(self, texts: list[str]) -> list[int]:
        if self.tok is None:
            return [max(1, int(len(t) * self.ratio)) for t in texts]
        out = []
        for i in range(0, len(texts), 2000):
            out += [len(e.ids) for e in self.tok.encode_batch(texts[i:i + 2000], add_special_tokens=False)]
        return out


# ---------- 入力 ----------
def _norm(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _match(rec: dict, where: dict | None) -> bool:
    for k, allowed in (where or {}).items():
        v = rec.get(k)
        if isinstance(allowed, list):
            if v not in allowed:
                return False
        elif v != allowed:
            return False
    return True


def load_source(src: dict, layer: str, role: str, min_chars: int) -> tuple[list[dict], list[str]]:
    """1 つの入力の指定 (path はワイルドカード可) を読む。返すのは (レコード, 見つからなかったパス)"""
    paths = sorted(glob.glob(str((ROOT / src["path"]) if not os.path.isabs(src["path"]) else src["path"])))
    if not paths:
        return [], [src["path"]]
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                text = (r.get(src.get("text_field", "text")) or "").strip()
                if len(text) < min_chars or not _match(r, src.get("where")):
                    continue
                kind = src.get("kind") or r.get("kind") or ("original" if role == "original" else "augmented")
                # 元のチャンクの鍵: 拡張はどのチャンクから作ったかで束ねる。無ければ 1 本ずつ別の束
                doc = r.get("doc") or r.get("source") or ""
                grp = r.get("src_key") or r.get("src_idx")
                if grp is None and r.get("sc"):
                    grp = "|".join(map(str, r["sc"]))
                recs.append({"text": text, "layer": layer, "role": role, "kind": str(kind), "doc": str(doc),
                             "group": f"{os.path.basename(p)}#{grp if grp is not None else i}",
                             "file": os.path.relpath(p, ROOT) if str(p).startswith(str(ROOT)) else p,
                             "rights": r.get("rights"), "ord": len(recs),
                             # 複数の文書から作った拡張 (SoG など) は、元の文書の全部を持つ。取り置きの判定に使う
                             "docs": [str(x) for x in (r.get("docs") or [])]})
    return recs, []


# ---------- 選別 ----------
def pick_balanced(recs: list[dict], need: int, rnd: random.Random, kind_share: dict | None) -> tuple[list[dict], int]:
    """拡張した文章を、元のチャンクごとに均等になるように need トークンまで選ぶ。返すのは (選んだもの, 選んだトークン数)"""
    if need <= 0 or not recs:
        return [], 0
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_kind[r["kind"]].append(r)
    quota = {}
    if kind_share:
        tot = sum(kind_share.values())
        quota = {k: int(need * v / tot) for k, v in kind_share.items()}
        rest_kinds = [k for k in by_kind if k not in quota]
        for k in rest_kinds:
            quota[k] = 0
    else:
        quota = {"*": need}
        by_kind = {"*": recs}
    picked, got = [], 0
    for kind, q in quota.items():
        pool = by_kind.get(kind, [])
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            groups[r["group"]].append(r)
        keys = sorted(groups)
        rnd.shuffle(keys)
        for k in keys:
            rnd.shuffle(groups[k])
        g = 0
        while g < q and keys:
            nxt = []
            for k in keys:                      # チャンクを一巡しながら 1 本ずつ
                if g >= q:
                    break
                r = groups[k].pop()
                picked.append(r)
                g += r["n"]
                if groups[k]:
                    nxt.append(k)
            keys = nxt
        got += g
    return picked, got


def resolve_budgets(cfg: dict, orig_tokens: dict[str, int]) -> dict[str, int]:
    total = int(cfg["total_tokens"])
    out, rem_layer = {}, None
    for name, lc in cfg["layers"].items():
        b = lc.get("budget") or {}
        if "share" in b:
            out[name] = int(total * float(b["share"]))
        elif "multiplier_of_original" in b:
            # 原文がまだ無い層は、assume_original_tokens (想定の原文の量) で計画を立てられる
            base = orig_tokens.get(name, 0) or int(b.get("assume_original_tokens", 0))
            out[name] = int(base * float(b["multiplier_of_original"]))
        elif "tokens" in b:
            out[name] = int(b["tokens"])
        elif b.get("remainder"):
            if rem_layer:
                raise SystemExit("budget: remainder を指定できる層は 1 つだけ")
            rem_layer = name
        else:
            raise SystemExit(f"層 {name}: budget に share / multiplier_of_original / tokens / remainder のどれかを書く")
    if rem_layer:
        out[rem_layer] = max(0, total - sum(out.values()))
    return out


def select(cfg: dict, counter: Counter_, allow_short: bool, verbose: bool = True, strict_holdout: bool = True):
    """strict_holdout: 除外一覧を読めないときに止める (build)。plan は警告を残して、除外なしで量を計算する
    (data/ は管理対象外なので、取り出した直後のリポジトリにも原文が無い状態での計画を許す)。"""
    seed = int(cfg.get("seed", 42))
    min_chars = int(cfg.get("min_chars", 60))
    excl, holdout_warnings = set(), []
    for f in cfg.get("exclude_docs_files", []) or []:
        fp = ROOT / f
        try:
            with fp.open(encoding="utf-8-sig") as fh:
                ids = {line.strip() for line in fh if line.strip() and not line.lstrip().startswith("#")}
        except (OSError, UnicodeError) as exc:
            ids, problem = set(), f"指定された評価用の除外一覧 {fp} を読み込めません。{exc}"
        else:
            problem = "" if ids else f"評価用の除外一覧 {fp} に文書 ID がありません。"
        if problem:
            if strict_holdout:
                raise SystemExit(problem)
            holdout_warnings.append(problem)
        excl.update(ids)
    excl |= set(cfg.get("exclude_docs", []) or [])

    layers, missing = {}, []
    for name, lc in cfg["layers"].items():
        o, a = [], []
        for src in lc.get("original", []) or []:
            r, m = load_source(src, name, "original", min_chars); o += r; missing += [(name, x) for x in m]
        for src in lc.get("augmented", []) or []:
            r, m = load_source(src, name, "augmented", min_chars); a += r; missing += [(name, x) for x in m]
        def held(r):     # 取り置きの文書が 1 つでも元になっていれば外す (SoG は複数の文書をまたぐ)
            return r["doc"] in excl or any(x in excl for x in r.get("docs", []))
        n_ex = sum(1 for r in o + a if held(r))
        o = [r for r in o if not held(r)]; a = [r for r in a if not held(r)]
        for part in (o, a):
            for r, n in zip(part, counter.count([r["text"] for r in part])):
                r["n"] = n
        layers[name] = {"orig": o, "aug": a, "excluded": n_ex}

    orig_tokens = {k: sum(r["n"] for r in v["orig"]) for k, v in layers.items()}
    budgets = resolve_budgets(cfg, orig_tokens)

    seen, report, selected, short = set(), {}, {}, []
    for li, (name, lc) in enumerate(cfg["layers"].items()):
        rnd = random.Random(seed * 1000 + li)
        L, budget = layers[name], budgets[name]
        dup = 0

        def uniq(rs):
            nonlocal dup
            out = []
            for r in rs:
                h = hashlib.md5(_norm(r["text"]).encode("utf-8")).hexdigest()
                if h in seen:
                    dup += 1
                    continue
                seen.add(h); out.append(r)
            return out
        orig = uniq(L["orig"]); aug = uniq(L["aug"])
        o_tok = sum(r["n"] for r in orig); a_tok = sum(r["n"] for r in aug)
        if o_tok > budget:                       # 原文だけで量を超える: 量まで入れる
            rnd.shuffle(orig)
            keep, g = [], 0
            for r in orig:
                if g >= budget:
                    break
                keep.append(r); g += r["n"]
            chosen_o, chosen_a, got_a, o_used = keep, [], 0, g
        else:
            chosen_o, o_used = orig, o_tok
            chosen_a, got_a = pick_balanced(aug, budget - o_tok, rnd, lc.get("kind_share"))
        got = o_used + got_a
        gap = max(0, budget - got)
        n_groups = len({r["group"] for r in orig}) or 1
        avg_aug = (a_tok / len(aug)) if aug else None
        report[name] = dict(role=lc.get("role", name), budget=budget, original_available=o_tok, augmented_available=a_tok,
                            original_used=o_used, augmented_used=got_a, used=got, shortfall=gap,
                            records_original=len(chosen_o), records_augmented=len(chosen_a), duplicates_dropped=dup,
                            excluded_by_holdout=L["excluded"], source_chunks=n_groups,
                            avg_tokens_per_augmented=round(avg_aug) if avg_aug else None,
                            has_augmented_source=bool(lc.get("augmented")), assumed_original=(o_tok == 0 and budget > 0 and "multiplier_of_original" in (lc.get("budget") or {})),
                            need_augmented_per_chunk=(round(gap / n_groups / (avg_aug or 450), 1) if gap and lc.get("augmented") and o_tok else 0),
                            kinds=dict(Counter(r["kind"] for r in chosen_o + chosen_a)))
        if gap > budget * 0.01:
            short.append(name)
        selected[name] = chosen_o + chosen_a
    info = dict(budgets=budgets, missing_inputs=missing, short_layers=short, tokenizer=counter.mode,
                total_target=int(cfg["total_tokens"]), total_used=sum(v["used"] for v in report.values()),
                holdout_warnings=holdout_warnings)
    if short and not allow_short and verbose is not None:
        info["blocked"] = True
    return selected, report, info


# ---------- 詰め込みと書き出し ----------
def split_long(recs: list[dict], max_len: int, counter: Counter_) -> tuple[list[dict], int]:
    """系列長を超える 1 本の文章を、行 (無ければ文) の切れ目で max_len 以下に分ける。返すのは (レコード, 分けた本数)。
    分けないと学習側で系列長より後ろが切り捨てられる (Web の長い文章を使うリプレイで起きる)"""
    out, n_split = [], 0
    for r in recs:
        if r["n"] <= max_len:
            out.append(r); continue
        units = [u for u in r["text"].split("\n") if u.strip()]
        if len(units) < 2:
            units = [u for u in re.split(r"(?<=[。.!?！？])", r["text"]) if u.strip()]
        ns = counter.count(units)
        cur, cn, pieces = [], 0, []
        for u, n in zip(units, ns):
            if cur and cn + n + 1 > max_len:
                pieces.append(("\n".join(cur), cn)); cur, cn = [], 0
            cur.append(u); cn += n + 1
        if cur:
            pieces.append(("\n".join(cur), cn))
        n_split += 1
        for text, _ in pieces:
            out.append({**r, "text": text})
    if n_split:
        for r, n in zip(out, counter.count([r["text"] for r in out])):
            r["n"] = n
    return out, n_split



def pack_in_order(recs: list[dict], max_len: int, sep: str, sep_n: int, rnd: random.Random) -> list[dict]:
    """原文を文書の順のまま詰める。文書の並びは混ぜるが、1 つの文書の中のチャンクは元の順で続ける
    (文書の終わりと次の文書の始まりが 1 つの系列に入ることはある)。混ぜて詰めると文書の中の前後のつながりが系列に残らない"""
    docs: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        docs[(r["file"], r["doc"])].append(r)
    keys = sorted(docs); rnd.shuffle(keys)
    out, cur, n = [], [], 0
    for k in keys:
        for r in sorted(docs[k], key=lambda x: x.get("ord", 0)):   # 安定な並べ替え: 分けた長い文章の順も保つ
            add = r["n"] + (sep_n if cur else 0)
            if cur and n + add > max_len:
                out.append((cur, n)); cur, n, add = [], 0, r["n"]
            cur.append(r); n += add
    if cur:
        out.append((cur, n))
    return [{"text": sep.join(x["text"] for x in c), "layer": c[0]["layer"], "n_tokens": n,
             "kinds": sorted({x["kind"] for x in c}), "n_pieces": len(c)} for c, n in out]


def pack(recs: list[dict], max_len: int, sep: str, sep_n: int, rnd: random.Random) -> list[dict]:
    """同じ層の文章を、系列長 max_len まで詰める。1 本で超えるものはそのまま 1 系列にする (学習側で切られる)"""
    recs = list(recs); rnd.shuffle(recs)
    out, cur, n = [], [], 0
    for r in recs:
        if cur and n + sep_n + r["n"] > max_len:
            out.append((cur, n)); cur, n = [], 0
        cur.append(r); n += r["n"] + (sep_n if len(cur) > 1 else 0)
    if cur:
        out.append((cur, n))
    return [{"text": sep.join(x["text"] for x in c), "layer": c[0]["layer"], "n_tokens": n,
             "kinds": sorted({x["kind"] for x in c}), "n_pieces": len(c)} for c, n in out]


def fmt(n: int) -> str:
    return f"{n / 1e4:,.0f} 万"


def print_report(report: dict, info: dict):
    print(f"トークン数の数え方: {info['tokenizer']}")
    print(f"{'層':<10}{'目標':>12}{'原文':>12}{'拡張(ある)':>13}{'使う':>12}{'不足':>12}  備考")
    for name, r in report.items():
        note = []
        if r["shortfall"] and r["assumed_original"]:
            note.append("原文がまだ無い (目標は想定の原文の量から計算)")
        elif r["shortfall"] and not r["has_augmented_source"]:
            note.append("原文が足りない (拡張の入力を持たない層)")
        elif r["shortfall"]:
            note.append(f"拡張があと 1 チャンクあたり約 {r['need_augmented_per_chunk']} 本要る (チャンク {r['source_chunks']:,} 個、1 本 約 {r['avg_tokens_per_augmented'] or 450} トークンとして)")
        if r["excluded_by_holdout"]:
            note.append(f"取り置きで除外 {r['excluded_by_holdout']:,} 件")
        if r["duplicates_dropped"]:
            note.append(f"重複 {r['duplicates_dropped']:,} 件を除外")
        print(f"{name:<10}{fmt(r['budget']):>12}{fmt(r['original_available']):>12}{fmt(r['augmented_available']):>13}"
              f"{fmt(r['used']):>12}{fmt(r['shortfall']):>12}  {'。'.join(note)}")
    print(f"{'計':<10}{fmt(info['total_target']):>12}{'':>12}{'':>13}{fmt(info['total_used']):>12}"
          f"{fmt(info['total_target'] - info['total_used']):>12}")
    for layer, p in info["missing_inputs"]:
        print(f"  ! 入力が見つからない ({layer}): {p}")
    for w in info.get("holdout_warnings", []):
        print(f"  ! {w} 評価用の文書を除外せずに計算した (build は止まる)")


def cmd_plan(a):
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    _, report, info = select(cfg, Counter_(cfg.get("tokenizer")), allow_short=True, strict_holdout=False)
    print_report(report, info)
    if a.json:
        json.dump({"report": report, "info": info}, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def cmd_build(a):
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    counter = Counter_(cfg.get("tokenizer"))
    selected, report, info = select(cfg, counter, allow_short=a.allow_short)
    print_report(report, info)
    if info["short_layers"] and not a.allow_short:
        raise SystemExit(f"量が足りない層がある: {info['short_layers']}。拡張を足すか、--allow-short で続行する (書き出していない)")
    out = Path(a.out); (out / "by_layer").mkdir(parents=True, exist_ok=True)
    pc = cfg.get("pack") or {}
    max_len, sep = int(pc.get("max_seq_len", 2048)), pc.get("separator", "\n\n")
    sep_n = counter.count([sep])[0]
    seed = int(cfg.get("seed", 42))
    seqs, layer_stats = [], {}
    for li, (name, recs) in enumerate(selected.items()):
        n_split = 0
        if pc.get("enabled", True) and pc.get("split_long", True):
            recs, n_split = split_long(recs, max_len, counter)
            selected[name] = recs
        with open(out / "by_layer" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps({k: r[k] for k in ("text", "layer", "role", "kind", "doc", "file", "n")}, ensure_ascii=False) + "\n")
        rp = random.Random(seed * 7919 + li)
        if pc.get("enabled", True) and pc.get("keep_doc_order", True):
            # 原文は文書の順のまま、拡張した文章は 1 本ずつ独立なので混ぜて詰める
            s = pack_in_order([r for r in recs if r["role"] == "original"], max_len, sep, sep_n, rp) + \
                pack([r for r in recs if r["role"] != "original"], max_len, sep, sep_n, rp)
        else:
            s = pack(recs, max_len, sep, sep_n, rp) if pc.get("enabled", True) else \
            [{"text": r["text"], "layer": name, "n_tokens": r["n"], "kinds": [r["kind"]], "n_pieces": 1} for r in recs]
        layer_stats[name] = dict(sequences=len(s), tokens=sum(x["n_tokens"] for x in s), long_texts_split=n_split,
                                 over_max_len=sum(1 for x in s if x["n_tokens"] > max_len),
                                 fill=round(sum(min(x["n_tokens"], max_len) for x in s) / max(len(s) * max_len, 1), 3))
        seqs += s
    random.Random(seed).shuffle(seqs)
    with open(out / "train.jsonl", "w", encoding="utf-8") as fh:
        for x in seqs:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    tot = sum(v["tokens"] for v in layer_stats.values()) or 1
    for k, v in layer_stats.items():
        v["share"] = round(v["tokens"] / tot, 4)
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    manifest = dict(name=cfg.get("name"), config=os.path.abspath(a.config),
                    config_sha256=hashlib.sha256(open(a.config, "rb").read()).hexdigest(), git_commit=commit,
                    seed=seed, tokenizer=info["tokenizer"], total_target=info["total_target"],
                    sequences=len(seqs), tokens=tot, layers=layer_stats, selection=report,
                    missing_inputs=info["missing_inputs"], allow_short=bool(a.allow_short), short_layers=info["short_layers"],
                    inputs={n: dict(Counter(r["file"] for r in recs)) for n, recs in selected.items()},
                    rights={n: dict(Counter(str(r.get("rights")) for r in recs)) for n, recs in selected.items()})
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n書き出し: {out}/train.jsonl  系列 {len(seqs):,} 本・{fmt(tot)}トークン")
    for k, v in layer_stats.items():
        print(f"  {k:<10} 系列 {v['sequences']:>8,} 本  {fmt(v['tokens']):>10}  割合 {v['share'] * 100:5.1f}%  詰まり具合 {v['fill'] * 100:.0f}%"
              + (f"  長い文章を分けた {v['long_texts_split']:,} 本" if v["long_texts_split"] else "")
              + (f"  系列長を超える 1 本物 {v['over_max_len']:,}" if v["over_max_len"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--config", required=True); p.add_argument("--json", default=""); p.set_defaults(fn=cmd_plan)
    b = sub.add_parser("build"); b.add_argument("--config", required=True); b.add_argument("--out", required=True)
    b.add_argument("--allow-short", action="store_true", help="量が足りない層があっても、あるだけ使って書き出す"); b.set_defaults(fn=cmd_build)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
