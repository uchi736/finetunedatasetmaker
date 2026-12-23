#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""学習コーパスの組み立て (2026-11-21)。

主 (知識を入れる対象)・隣接 (分野の文書)・リプレイ (一般のデータ) の 3 つの層を、設定ファイルの配分どおりに
トークン数で量をそろえて 1 つの学習データにする。配分・入力・乱数の種はすべて設定ファイルに書く。

  plan  : 何も書き出さない。層ごとの「目標・今あるもの・不足」と、不足を埋めるのに要る拡張の本数を表示する
  build : 選別 → 重複の除去 → 層ごとに系列長まで詰める → 全体を混ぜる → train.jsonl と manifest.json を書き出す

使い方 (リポジトリの直下で実行する。ホストでも動くが、正確なトークン数は tokenizers の入ったコンテナで数える):
  python3 scripts/corpus/build_training_corpus.py plan  --config configs/corpus/mix_200m.yaml
  python3 scripts/corpus/build_training_corpus.py build --config configs/corpus/mix_200m.yaml --out data/output/mix_200m_v0
  docker run --rm --memory=4g --memory-swap=4g --network none --user "$(id -u):$(id -g)" \\
      -v "$AI_STACK:$AI_STACK:ro" -v "$PWD/data/output:$PWD/data/output" -w "$PWD" cpt-pipeline-corpus:dev \\
      python3 scripts/corpus/build_training_corpus.py build --config configs/corpus/mix_200m.yaml --out data/output/<名前>
  - AI_STACK はリポジトリの 2 つ上の置き場 (AI_STACK=$(cd ../.. && pwd))。入力・トークナイザ・llm-trainer の評価用のチャンクが
    この下にあるので、コンテナにも同じパスで読み取り専用で見せる。書き込めるのは出力の置き場 (data/output) だけにする
  - メモリ: 全層の文章をメモリに持つ。最大の使用量は入力の jsonl の合計の約 3.6 倍だった (2026-12-23、mix_200m の今ある入力
    約 0.22 GB で plan 約 0.66 GB・build 約 0.78 GB)。--memory は入力の合計の 4 倍を目安にする (4g で入力 約 1 GB まで)。
    入力が増えてそれを超えるときは、入力の量を理由として記録してから上げる
  - 既存の --out には書かない (--overwrite で上書きする。前の train.jsonl・manifest.json・by_layer は消してから書く)
  - 組み立てた train.jsonl は 1 行が 1 系列 (系列長以下) である。学習側 (llm-trainer) は data.pack: false か rows で 1 行を
    1 サンプルとして読み、data.max_length を manifest.json の pack.max_tokens (系列の n_tokens の最大) 以上にする。rows は行の
    終わりに EOS を足すので 1 を、false で BOS を付ける事前学習版のトークナイザも 1 を足す (pack.max_length_needed)。
    pack: true では系列をつないで切り直す

設定ファイルの形は configs/corpus/mix_200m.yaml を参照。層の量の決め方 (budget) は次のどれか 1 つ:
  share: 0.10                   全体に対する割合
  multiplier_of_original: 100   その層の原文のトークン数の何倍か (原文を含む)。原文がまだ無いときは
                                assume_original_tokens で想定の量を書くと、計画 (plan) を立てられる
  tokens: 20000000              トークン数の指定
  remainder: true               残り全部 (1 つの層だけ)

選び方:
  - 原文は全部入れる (原文だけで量を超える場合は、乱数の種で決まる順に量まで入れる)
  - 拡張した文章は、残りの量を「元のチャンクごとに均等」に埋める (チャンクを一巡しながら 1 本ずつ取る)。
    kind_share で種類ごとの割合を指定できる (例: spa 0.9、sog 0.1)。種類は「_」で区切った前の部分でも照らす
    (sog_cot は sog に数える)。kind_share に無い種類は使わず、本数を表示する。割合 0 の種類も使わない (警告は出さない。
    例: spa 1.0、sog 0 で SoG を入れない配合)。割合の合計は 0 より大きくする。割り当てきれなかった分は、
    層の kind_share_fill: true のときだけ、ほかの種類 (割合 0 の種類を除く) の残りで埋める (既定は埋めない)
  - 同じ組の SoG が複数の入力ファイルにあれば、1 つのファイルの分だけを使う (全件の出力 (.sog.json の result.complete が true)、
    作成の新しいもの、設定で後に書いたもの、の順に選ぶ。1 つのファイルの中の同じ組は全部使う)。同じ組とするのは、出典のコーパスと
    その版 (.sog.json の input.sha256)・行の種類・元のチャンク (src_idxs)・文書 (docs) が同じ行。src_idxs の無い行は src_key で照らす。
    学習コンソールの src_key (sog:<組の番号>) は抽出の回ごとの通し番号で、除外の指定が違う回では同じ組でも番号がずれるため。
    版が違う出力 (片方だけに記録がある出力を含む) は別の組とみなし、両方を使って警告する
  - 量が足りない層があると build は止まる (--allow-short で、あるだけ使って続行)
  - 系列長を超える長い文章は、行や文の切れ目で分けてから詰める (pack.split_long: false で止められる)。分けた断片には空行を
    入れない (pack.keep_blank_lines: true で、段落の間の空行を残す。既定は false で、従来と同じ出力)。
    SoG (kind が sog で始まる) は分けない。系列長を超える SoG は、問いと答えが別の系列に入るので使わず、本数を表示する
  - 原文は文書の順のまま詰める (pack.keep_doc_order: false で、混ぜて詰める前の動きに戻せる)

評価用のデータの除外 (外した数は表と manifest.json に残す):
  exclude_docs_files: [...]     評価用の除外文書の一覧 (書き方は scripts/augment/holdout.py の read_doc_list)。その原文と、
                                そこから作った拡張は入れない (拡張に docs の欄があれば、どれか 1 つでも当たれば外す)
  exclude_docs: [...]           同じく、設定に直接書く文書 ID
                                → 文書 ID が 1 つもコーパスに無い一覧があると build は止まる (plan は警告)。
                                  一部だけ無いときは、警告して manifest.json に残す
  exclude_chunks_files: [...]   評価用のチャンク (jsonl の text。llm-trainer の CPT の設定の data.eval_path など)。本文が重なる
                                文章 (holdout.overlap) と、重なる原文から作った拡張 (src_key、または corpus と src_idx・src_idxs
                                で元のチャンクを辿る) を入れない。判定は exclude_chunks_min_share (既定 0.5)・
                                exclude_chunks_min_span (50)・exclude_chunks_min_contain (0.3) で変えられる (null でその判定を使わない)
  exclude_eval_questions_files: [...]
                                評価の設問 (jsonl の question。無ければ query、text。読み方は holdout.load_eval_questions)。
                                問いの行 (「問:」「Q:」) が設問と似た文章を入れない
                                (holdout.question_overlap、文字 3-gram の Jaccard が exclude_eval_questions_threshold 以上。既定 0.6)。
                                設問の根拠と同じ組の SoG であることだけでは外さない (SoG は文書をまたぐ組のほぼ全部に当たるので、
                                測りたいものが消える。組の重なりは評価の側で層別に数える)
  指定したファイルが読めない・中身が無いと build は止まる (plan は警告し、その除外をせずに計算する)。
  設定の鍵は既知の一覧と照らし、知らない鍵があると build は止まる (plan は警告。綴りの近い鍵を示す)
"""
from __future__ import annotations

import argparse
import difflib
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
sys.path.insert(0, str(ROOT / "scripts" / "augment"))
import holdout as H  # noqa: E402  (評価用のデータとの重なりの判定。SoG の参照関係の抽出・学習の開始前の確認と同じ部品)

# ---------- 設定の鍵 ----------
# 知らない鍵があれば止める (綴りを誤った鍵が黙って無視され、評価用の文書が学習データに入るのを防ぐ)
KEYS = {
    "top": {"name", "total_tokens", "seed", "min_chars", "tokenizer", "pack", "layers",
            "exclude_docs_files", "exclude_docs", "exclude_chunks_files", "exclude_chunks_min_share",
            "exclude_chunks_min_span", "exclude_chunks_min_contain", "exclude_eval_questions_files",
            "exclude_eval_questions_threshold"},
    "tokenizer": {"file", "ratio"},
    "pack": {"enabled", "max_seq_len", "separator", "split_long", "keep_doc_order", "keep_blank_lines"},
    "layer": {"role", "budget", "original", "augmented", "kind_share", "kind_share_fill"},
    "budget": {"share", "multiplier_of_original", "assume_original_tokens", "tokens", "remainder"},
    "source": {"path", "kind", "where", "text_field"},
}
LIST_KEYS = ("exclude_docs_files", "exclude_docs", "exclude_chunks_files", "exclude_eval_questions_files")


def _unknown_keys(d: dict, known: set, where: str) -> list[str]:
    out = []
    for k in d:
        if k in known:
            continue
        near = difflib.get_close_matches(str(k), sorted(known), n=1, cutoff=0.6)
        out.append(f"{where} {k} は使えない。" + (f"{near[0]} の誤りか。" if near else f"使える鍵は {'、'.join(sorted(known))}。"))
    return out


def check_config(cfg) -> tuple[list[str], list[str]]:
    """設定の鍵と形を確かめる。返すのは (build を止める問題, plan も止める問題 (量を計算できない))"""
    bad, fatal = [], []
    if not isinstance(cfg, dict):
        return bad, ["設定ファイルの中身が「鍵: 値」の対応表ではない。"]
    bad += _unknown_keys(cfg, KEYS["top"], "設定の鍵")
    for k in LIST_KEYS:
        v = cfg.get(k)
        if v is not None and not (isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v)):
            bad.append(f"{k} は文字列の一覧 ([...]) で書く。")
    for k in ("tokenizer", "pack"):
        v = cfg.get(k)
        if v is None:
            continue
        if isinstance(v, dict):
            bad += _unknown_keys(v, KEYS[k], f"{k} の鍵")
        else:
            fatal.append(f"{k} は「鍵: 値」の対応表で書く。")
    pk = cfg.get("pack")
    if isinstance(pk, dict) and pk.get("keep_blank_lines") is not None and not isinstance(pk["keep_blank_lines"], bool):
        bad.append("pack.keep_blank_lines は true か false で書く。")
    if "total_tokens" not in cfg:
        fatal.append("total_tokens (全体のトークン数) が無い。")
    layers = cfg.get("layers")
    if not isinstance(layers, dict) or not layers:
        return bad, fatal + ["layers (層の設定) が無いか、「鍵: 値」の対応表ではない。"]
    for name, lc in layers.items():
        w = f"layers.{name}"
        if not isinstance(lc, dict):
            fatal.append(f"{w} は「鍵: 値」の対応表で書く。")
            continue
        bad += _unknown_keys(lc, KEYS["layer"], f"{w} の鍵")
        b = lc.get("budget")
        if isinstance(b, dict):
            bad += _unknown_keys(b, KEYS["budget"], f"{w}.budget の鍵")
        elif b is not None:
            fatal.append(f"{w}.budget は「鍵: 値」の対応表で書く。")
        ks = lc.get("kind_share")
        if ks is not None:
            # 割合 0 は「その種類を使わない」(例: sog: 0 で SoG を入れない配合)。合計が 0 では量を割り当てられない
            if not (isinstance(ks, dict) and ks and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < float("inf") for v in ks.values())):
                fatal.append(f"{w}.kind_share は「種類: 0 以上の割合」の対応表で書く。")
            elif not sum(ks.values()) > 0:
                fatal.append(f"{w}.kind_share の割合の合計が 0 である。使う種類に 0 より大きい割合を書く。")
        if lc.get("kind_share_fill") is not None and not isinstance(lc["kind_share_fill"], bool):
            bad.append(f"{w}.kind_share_fill は true か false で書く。")
        for role in ("original", "augmented"):
            srcs = lc.get(role)
            if srcs is None:
                continue
            if not isinstance(srcs, list):
                fatal.append(f"{w}.{role} は一覧 ([...]) で書く。")
                continue
            for i, src in enumerate(srcs):
                ws = f"{w}.{role}[{i}]"
                if not isinstance(src, dict):
                    fatal.append(f"{ws} は「鍵: 値」の対応表で書く。")
                    continue
                bad += _unknown_keys(src, KEYS["source"], f"{ws} の鍵")
                if not isinstance(src.get("path"), str) or not src["path"].strip():
                    fatal.append(f"{ws} に path (入力のファイル) が無い。")
                if src.get("where") is not None and not isinstance(src["where"], dict):
                    fatal.append(f"{ws}.where は「鍵: 値」の対応表で書く。")
    return bad, fatal


def _reason(exc: BaseException) -> str:
    """メッセージの括弧の中に入れる例外の理由 (1 行)。OSError はパスを繰り返さない strerror を使う"""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return " ".join(str(exc).split()) or type(exc).__name__


def load_config(path) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SystemExit(f"設定ファイル {path} を読み込めない ({_reason(exc)})。") from None


# ---------- トークン数 ----------
class Counter_:
    """トークン数を数える。tokenizer.json があり tokenizers が入っていれば正確に、無ければ「字数 × 比」で見積もる"""

    def __init__(self, cfg: dict | None):
        cfg = cfg if isinstance(cfg, dict) else {}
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


def _abs(f) -> Path:
    """設定に書いたパス (リポジトリの直下からの相対パスか絶対パス)。manifest に残すので「..」を畳む"""
    p = Path(os.path.expanduser(str(f)))
    return Path(os.path.normpath(p if p.is_absolute() else ROOT / p))


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _examples(xs: list[str], n: int = 5) -> str:
    return "、".join(xs[:n]) + (f" ほか {len(xs) - n:,} 件" if len(xs) > n else "")


def _is_sog(r: dict) -> bool:
    """SoG の文章か (設定の kind か、行の kind が sog で始まる)"""
    return str(r.get("kind") or "").startswith("sog") or str(r.get("row_kind") or "").startswith("sog")


def _match(rec: dict, where: dict | None) -> bool:
    for k, allowed in (where or {}).items():
        v = rec.get(k)
        if isinstance(allowed, list):
            if v not in allowed:
                return False
        elif v != allowed:
            return False
    return True


def load_source(src: dict, layer: str, role: str, min_chars: int, known_docs: set | None = None,
                skipped: dict | None = None, files: list | None = None) -> tuple[list[dict], list[str]]:
    """1 つの入力の指定 (path はワイルドカード可) を読む。返すのは (レコード, 見つからなかったパス)。
    known_docs: 読んだ行 (条件で外した行を含む) の文書 ID を足す集合 (評価用の除外文書の一覧の照合に使う)。
    skipped: 条件 (min_chars・where) で外した行の {(ファイル名, 空でない行の番号): 本文} を足す辞書 (原文の入力だけ。
    評価用のチャンクと重なるかを、そこから作った拡張に及ぼすのに使う)。files: ファイルごとの行数を足す一覧"""
    paths = sorted(glob.glob(str((ROOT / src["path"]) if not os.path.isabs(src["path"]) else src["path"])))
    if not paths:
        return [], [src["path"]]
    recs = []
    for p in paths:
        base, ne, n0 = os.path.basename(p), -1, len(recs)
        rel = os.path.relpath(p, ROOT) if str(p).startswith(str(ROOT)) else p
        with open(p, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                ne += 1                 # 空でない行の番号 (拡張の src_idx・src_idxs は、この番号で元のチャンクを指す)
                r = json.loads(line)
                text = (r.get(src.get("text_field", "text")) or "").strip()
                doc = r.get("doc") or r.get("source") or ""
                docs = [str(x) for x in (r.get("docs") or [])]
                if known_docs is not None:
                    if doc:
                        known_docs.add(str(doc))
                    known_docs.update(docs)
                if len(text) < min_chars or not _match(r, src.get("where")):
                    if skipped is not None:
                        skipped[(base, ne)] = text
                    continue
                kind = src.get("kind") or r.get("kind") or ("original" if role == "original" else "augmented")
                # 元のチャンクの鍵: 拡張はどのチャンクから作ったかで束ねる。無ければ 1 本ずつ別の束
                grp = r.get("src_key") or r.get("src_idx")
                if grp is None and r.get("sc"):
                    grp = "|".join(map(str, r["sc"]))
                ids = r.get("src_idxs") if isinstance(r.get("src_idxs"), list) else [r.get("src_idx")]
                srcs = tuple(x for x in ids if isinstance(x, int) and not isinstance(x, bool))
                corpus = str(r.get("corpus") or "")
                recs.append({"text": text, "layer": layer, "role": role, "kind": str(kind), "doc": str(doc),
                             "group": f"{base}#{grp if grp is not None else i}",
                             "file": rel, "rights": r.get("rights"), "ord": len(recs),
                             # 複数の文書から作った拡張 (SoG など) は、元の文書の全部を持つ。取り置きの判定に使う
                             "docs": docs,
                             # 評価用のチャンクとの重なりを辿る鍵: 原文は (ファイル名, 行の番号)、拡張は元のチャンク (corpus と
                             # src_idx・src_idxs。run_spa.py・sog_pipeline.py が書く) と src_key
                             "src": (base, ne) if role == "original" else None,
                             "links": [(corpus, x) for x in srcs] if corpus and role != "original" else [],
                             "skey": None if r.get("src_key") is None else str(r["src_key"]),
                             "row_kind": str(r.get("kind") or ""), "corpus": corpus, "srcs": srcs})
        if files is not None:
            files.append(dict(file=rel, path=p, layer=layer, role=role, rows=ne + 1, loaded=len(recs) - n0))
    return recs, []


def sog_sidecar(path: str, sha: str) -> dict | None:
    """学習コンソールの SoG の出力 (<名前>.jsonl) に並ぶ <名前>.sog.json の記録。無ければ None"""
    if not str(path).endswith(".jsonl"):
        return None
    sp = Path(str(path)[:-len(".jsonl")] + ".sog.json")
    if not sp.is_file():
        return None
    try:
        d = json.loads(sp.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        d = None
    if not isinstance(d, dict):
        return dict(file=sp.name, readable=False)
    res = d.get("result") if isinstance(d.get("result"), dict) else {}
    out = d.get("output") if isinstance(d.get("output"), dict) else {}
    inp = d.get("input") if isinstance(d.get("input"), dict) else {}
    ver = inp.get("sha256") if isinstance(inp.get("sha256"), str) and inp.get("sha256") else None
    return dict(file=sp.name, readable=True, name=d.get("name"), created=d.get("created"), complete=res.get("complete"),
                rows=out.get("rows"), sha256_match=(out.get("sha256") == sha) if out.get("sha256") else None,
                corpus_sha256=ver)          # 生成に使ったコーパスの版 (同じ組の SoG の照合に使う)


# ---------- 評価用のデータ ----------
def read_doc_lists(cfg: dict) -> tuple[list[dict], list[str]]:
    """評価用の除外文書の一覧 (exclude_docs_files) を読めるかを確かめる。返すのは ([{path, sha256, ids}], 問題)。
    読めない・UTF-8 でない・文書 ID が無い一覧は問題として返す (build は止まり、plan は除外せずに計算する)。
    コーパスとの照合は、入力を読んだ後に文書 ID を渡して読み直してから行う (select)"""
    out, problems = [], []
    files = cfg.get("exclude_docs_files")
    for f in files if isinstance(files, list) else []:
        fp = _abs(f)
        try:
            ids = H.read_doc_list(fp)
            sha = _sha256(fp)
        except (OSError, UnicodeError) as exc:
            problems.append(f"指定された評価用の除外文書の一覧 {fp} を読み込めない ({_reason(exc)})。")
            continue
        if not ids:
            problems.append(f"評価用の除外文書の一覧 {fp} に文書 ID がない。")
            continue
        out.append(dict(path=str(fp), sha256=sha, ids=ids))
    return out, problems


def read_eval_chunks(cfg: dict) -> tuple[dict | None, list[str]]:
    """評価用のチャンク (exclude_chunks_files) を読む。返すのは ({files, texts, rule} か None, 問題)"""
    files = cfg.get("exclude_chunks_files")
    if not isinstance(files, list) or not files:
        return None, []
    rule = dict(min_share=cfg.get("exclude_chunks_min_share", 0.5), min_span=cfg.get("exclude_chunks_min_span", 50),
                min_contain=cfg.get("exclude_chunks_min_contain", 0.3))
    for k, v in rule.items():
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return None, [f"評価用のチャンクの重なりの判定 (exclude_chunks_{k}) は数で書く (その判定を使わないときは null)。"]
    try:
        H.overlap([], [], **rule)               # 判定の値を確かめる (範囲の外なら ValueError)
    except (TypeError, ValueError) as exc:
        return None, [f"評価用のチャンクの重なりの判定の設定が正しくない。{exc}"]
    texts, info, problems = [], [], []
    for f in files:
        fp = _abs(f)
        try:
            t = H.load_eval_texts(fp)
            H.overlap([], t, **rule)            # 照合に使える本文があるか (短い本文だけなら ValueError)
            sha = _sha256(fp)
        except OSError as exc:
            problems.append(f"指定された評価用のチャンクの一覧 {fp} を読み込めない ({_reason(exc)})。")
            continue
        except ValueError as exc:
            problems.append(f"評価用のチャンクの一覧 {fp} を使えない。{exc}")
            continue
        info.append(dict(path=str(fp), sha256=sha, rows=len(t)))
        texts += t
    return (dict(files=info, texts=texts, rule=rule) if texts else None), problems


def read_eval_questions(cfg: dict) -> tuple[dict | None, list[str]]:
    """評価の設問 (exclude_eval_questions_files。jsonl の question、無ければ query、text) を読む。
    返すのは ({files, texts, threshold} か None, 問題)"""
    files = cfg.get("exclude_eval_questions_files")
    if not isinstance(files, list) or not files:
        return None, []
    thr = cfg.get("exclude_eval_questions_threshold", 0.6)
    if isinstance(thr, bool) or not isinstance(thr, (int, float)):
        return None, ["評価の設問の類似の閾値 (exclude_eval_questions_threshold) は 0 より大きく 1 以下の数で書く。"]
    try:
        H.question_overlap([], [], threshold=thr)      # 閾値を確かめる (範囲の外なら ValueError)
    except (TypeError, ValueError) as exc:
        return None, [f"評価の設問の類似の閾値 (exclude_eval_questions_threshold) が正しくない。{exc}"]
    texts, info, problems = [], [], []
    for f in files:
        fp = _abs(f)
        try:
            # 読み方は holdout.py の check と同じ (行番号付きの誤り。設問の無い行は飛ばし、1 問も無ければ ValueError)
            q = H.load_eval_questions(fp)
            sha = _sha256(fp)
        except OSError as exc:
            problems.append(f"指定された評価の設問の一覧 {fp} を読み込めない ({_reason(exc)})。")
            continue
        except ValueError as exc:
            problems.append(f"評価の設問の一覧 {fp} を使えない。{exc}")
            continue
        info.append(dict(path=str(fp), sha256=sha, rows=len(q)))
        texts += q
    return (dict(files=info, texts=texts, threshold=float(thr), ngram=3) if texts else None), problems


def sog_pair_key(r: dict) -> tuple | None:
    """SoG の行の組の鍵 (コーパスの版を除く)。元のチャンク (src_idxs、無ければ src_idx) のある行は
    (出典のコーパス, 行の種類, 元のチャンク, 文書)、無い行は (出典のコーパス, 行の種類, src_key)。どちらも無ければ None。
    学習コンソールの src_key (sog:<組の番号>) は、抽出の回ごとの通し番号である。除外文書・評価用のチャンク・規則が違う回では、
    同じ組でも番号がずれるので、元のチャンクがある行には使わない"""
    kind = r["row_kind"] or r["kind"]
    if r["srcs"]:
        return (r["corpus"], kind, "chunks", r["srcs"], tuple(r["docs"]))
    if r["skey"] is not None:
        return (r["corpus"], kind, "src_key", r["skey"])
    return None


def dedup_sog(layers: dict, files: list[dict]) -> tuple[dict[str, int], list[dict], list[str]]:
    """同じ組の SoG が複数の入力ファイルにあれば、1 つのファイルの分だけを使う。組は sog_pair_key とコーパスの版
    (.sog.json の input.sha256。記録の無い出力は「版が不明」) で照らす。版が違う出力どうし (片方だけに記録がある場合を含む) は、
    元のチャンクの番号が同じでも別の組とみなし、両方を使って警告する (コーパスが変わると、同じ番号が別のチャンクを指すため)。
    学習コンソールは指示文や検査が変わると別の結果として全組を作るので、試作と全件の出力を両方入れると同じ組が 2 本ずつになる。
    使うファイルは、全件の出力 (.sog.json の result.complete が true)、作成の新しいもの、設定で後に書いたもの、の順に選ぶ。
    1 つのファイルの中の同じ組 (1 組に複数本を作る場合) はそのまま使う。返すのは (層 → 外した本数, [{kept, dropped, rows}], 警告)"""
    rank, ver = {}, {}
    for k, f in enumerate(files):
        sc = f.get("sog") or {}
        rank[f["file"]] = (sc.get("complete") is True, str(sc.get("created") or ""), k)
        ver[f["file"]] = sc.get("corpus_sha256")
    by_key: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    by_pair: dict[tuple, set[str]] = defaultdict(set)          # 版を除いた組 → ファイル (版の違いの警告に使う)
    for L in layers.values():
        for r in L["aug"]:
            key = sog_pair_key(r) if _is_sog(r) else None
            if key is not None:
                by_key[key + (ver.get(r["file"]),)][r["file"]].append(r)
                by_pair[key].add(r["file"])
    cross = Counter()
    for fs in by_pair.values():
        fs = sorted(fs)
        cross.update((a, b) for i, a in enumerate(fs) for b in fs[i + 1:] if ver.get(a) != ver.get(b))
    warnings = [f"SoG の出力 {a} と {b} に同じ組が {n:,} 組あるが、コーパスの版 (.sog.json の input.sha256) が異なるか記録がないため、"
                "両方を使う。" for (a, b), n in sorted(cross.items())]
    drop, pairs = set(), Counter()
    for per_file in by_key.values():
        if len(per_file) < 2:
            continue
        keep = max(per_file, key=lambda f: rank.get(f, (False, "", -1)))
        for f, rs in per_file.items():
            if f != keep:
                drop.update(id(r) for r in rs)
                pairs[(keep, f)] += len(rs)
    counts = {}
    for name, L in layers.items():
        n0 = len(L["aug"])
        L["aug"] = [r for r in L["aug"] if id(r) not in drop]
        counts[name] = n0 - len(L["aug"])
    return counts, [dict(kept=k, dropped=d, rows=n) for (k, d), n in sorted(pairs.items())], warnings


def exclude_eval_chunks(layers: dict, ec: dict, skipped: dict) -> tuple[dict[str, dict], int]:
    """評価用のチャンクと本文が重なる原文・拡張と、重なる原文から作った拡張を外す。
    元のチャンクは、src_key (同じ層の原文の src_key) と、corpus と src_idx・src_idxs (原文の入力のファイル名と空でない行の番号) で辿る。
    条件で外した原文の行も、拡張が指していれば調べる。元のチャンクを辿れない拡張は本文だけで判定し、本数を残す。
    返すのは (層 → 内訳, 重なりのある評価用のチャンクの数)"""
    items = [("o", r) for L in layers.values() for r in L["orig"]] + [("a", r) for L in layers.values() for r in L["aug"]]
    refs = sorted({x for L in layers.values() for r in L["aug"] for x in r["links"] if x in skipped})
    hits = H.overlap([r["text"] for _, r in items] + [skipped[x] for x in refs], ec["texts"], **ec["rule"])
    known = {r["src"] for L in layers.values() for r in L["orig"]} | set(skipped)
    okeys = {name: {r["skey"] for r in L["orig"] if r["skey"] is not None} for name, L in layers.items()}
    held_src, held_key, hit = set(), defaultdict(set), set()
    for i in hits:
        if i >= len(items):
            held_src.add(refs[i - len(items)])
            continue
        k, r = items[i]
        hit.add(id(r))
        if k == "o":
            held_src.add(r["src"])
            if r["skey"] is not None:
                held_key[r["layer"]].add(r["skey"])
    out = {}
    for name, L in layers.items():
        # original: 重なる原文、augmented: 本文が重なる拡張、augmented_from_original: 重なる原文から作った拡張、
        # augmented_source_unknown: 元のチャンクを辿れず本文だけで判定した拡張 (外していない)
        d = dict(original=0, augmented=0, augmented_from_original=0, augmented_source_unknown=0)
        o = [r for r in L["orig"] if id(r) not in hit]
        d["original"] = len(L["orig"]) - len(o)
        a = []
        for r in L["aug"]:
            if id(r) in hit:
                d["augmented"] += 1
                continue
            if any(x in held_src for x in r["links"]) or (r["skey"] is not None and r["skey"] in held_key[name]):
                d["augmented_from_original"] += 1
                continue
            if not (any(x in known for x in r["links"]) or (r["skey"] is not None and r["skey"] in okeys[name])):
                d["augmented_source_unknown"] += 1      # 本文だけで判定した (元のチャンクを辿れない)
            a.append(r)
        L["orig"], L["aug"] = o, a
        out[name] = d
    return out, len({h["eval"] for h in hits.values()})


def exclude_eval_questions(layers: dict, eq: dict) -> tuple[dict[str, dict], dict]:
    """問いの行が評価の設問と似た文章を外す (原文も拡張も)。返すのは (層 → 内訳, 全体の数)。
    参考として、問いの行を持たない拡張 (設例・対話の型など) のうち、設問の本文の大半 (20 字の並びの 5 割以上) を含むものを
    層ごとに数える (外さない。設問がどれも短く本文で照らせないときは None)"""
    out, hit_q, lines, aux = {}, set(), 0, {}
    for name, L in layers.items():
        no, recs = len(L["orig"]), L["orig"] + L["aug"]
        sim = H.question_overlap([r["text"] for r in recs], eq["texts"], threshold=eq["threshold"], ngram=eq["ngram"])
        drop = {i for i, _, _ in sim}
        hit_q |= {j for _, j, _ in sim}
        qs = [len(H.questions(r["text"])) for r in recs]
        lines += sum(qs)
        n_o = sum(1 for i in drop if i < no)
        out[name] = dict(original=n_o, augmented=len(drop) - n_o)
        if aux is not None:
            rest = [r["text"] for i, r in enumerate(recs) if i >= no and i not in drop and not qs[i]]
            try:
                aux[name] = len(H.overlap(rest, eq["texts"], min_span=None, min_share=None, min_contain=0.5))
            except ValueError:                   # 設問がどれも短い (正規化した後に 20 字未満)
                aux = None
        L["orig"] = [r for i, r in enumerate(L["orig"]) if i not in drop]
        L["aug"] = [r for i, r in enumerate(L["aug"]) if i + no not in drop]
    return out, dict(eval_hit=len(hit_q), question_lines=lines, text_overlap=aux)


# ---------- 選別 ----------
def kind_family(kind: str, keys) -> str | None:
    """kind_share の鍵のうち、種類 kind に当たるもの。「_」で区切った前の部分でも照らす (sog_cot → sog、spa_qa_ct → spa)。無ければ None"""
    k = kind
    while True:
        if k in keys:
            return k
        if "_" not in k:
            return None
        k = k.rsplit("_", 1)[0]


def _round_robin(groups: dict[str, list[dict]], keys: list[str], q: int) -> tuple[list[dict], int]:
    """チャンク (束) を一巡しながら 1 本ずつ、q トークンまで取る。groups から取ったものを除く"""
    picked, g = [], 0
    while g < q and keys:
        nxt = []
        for k in keys:
            if g >= q:
                break
            r = groups[k].pop()
            picked.append(r)
            g += r["n"]
            if groups[k]:
                nxt.append(k)
        keys = nxt
    return picked, g


def pick_balanced(recs: list[dict], need: int, rnd: random.Random, kind_share: dict | None,
                  fill: bool = False) -> tuple[list[dict], int, dict]:
    """拡張した文章を、元のチャンクごとに均等になるように need トークンまで選ぶ。
    返すのは (選んだもの, 選んだトークン数, 種類ごとの内訳 {種類: {share, quota, available, used, filled}})。
    fill: 割り当てきれなかった分を、kind_share にあるほかの種類 (割合 0 の種類を除く) の残りで埋める"""
    if need <= 0 or not recs:
        return [], 0, {}
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_kind[(kind_family(r["kind"], kind_share) or r["kind"]) if kind_share else r["kind"]].append(r)
    quota = {}
    if kind_share:
        tot = sum(kind_share.values())
        quota = {k: int(need * v / tot) for k, v in kind_share.items()}
        rest_kinds = [k for k in by_kind if k not in quota]
        for k in rest_kinds:                    # kind_share に無い種類は使わない (select が本数を表示する)
            quota[k] = 0
    else:
        quota = {"*": need}
        by_kind = {"*": recs}
    picked, got, detail, left = [], 0, {}, []
    for kind, q in quota.items():
        pool = by_kind.get(kind, [])
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            groups[r["group"]].append(r)
        keys = sorted(groups)
        rnd.shuffle(keys)
        for k in keys:
            rnd.shuffle(groups[k])
        p, g = _round_robin(groups, keys, q)
        picked += p
        got += g
        if kind_share and kind in kind_share:
            detail[kind] = dict(share=kind_share[kind], quota=q, available=sum(r["n"] for r in pool), used=g, filled=0)
            if kind_share[kind] > 0:            # 割合 0 の種類は使わない (ほかの種類の不足も埋めない)
                left += [r for k in sorted(groups) for r in groups[k]]
    if fill and kind_share and got < need and left:
        groups = defaultdict(list)
        for r in left:
            groups[r["group"]].append(r)
        keys = sorted(groups)
        rnd.shuffle(keys)
        for k in keys:
            rnd.shuffle(groups[k])
        p, g = _round_robin(groups, keys, need - got)
        picked += p
        got += g
        for r in p:
            d = detail[kind_family(r["kind"], kind_share)]
            d["used"] += r["n"]
            d["filled"] += r["n"]
    return picked, got, detail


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
    """入力を読み、評価用のデータを外し、層ごとに量まで選ぶ。返すのは (層 → 選んだレコード, 層ごとの表, 全体の情報)。
    strict_holdout: 設定の鍵や評価用のデータの除外の指定に問題があれば止める (build)。plan は問題を警告として残し、
    その除外をせずに量を計算する (data/ は管理対象外なので、取り出した直後のリポジトリにも原文が無い状態での計画を許す)。"""
    bad, fatal = check_config(cfg)
    if fatal:
        raise SystemExit("設定ファイルに問題がある。\n" + "\n".join(f"  - {x}" for x in fatal + bad))
    seed = int(cfg.get("seed", 42))
    min_chars = int(cfg.get("min_chars", 60))
    max_len = int((cfg.get("pack") or {}).get("max_seq_len", 2048))

    # 評価用のデータ: 入力を読む前に、指定したファイルを読めるかを確かめる (build は読めなければここで止まる)
    lists, holdout_warnings = read_doc_lists(cfg)
    ec, ec_problems = read_eval_chunks(cfg)
    eq, eq_problems = read_eval_questions(cfg)
    eval_problems = ec_problems + eq_problems
    if strict_holdout and (bad or holdout_warnings or eval_problems):
        raise SystemExit("\n".join(bad + holdout_warnings + eval_problems + ["書き出していない。"]))
    inline = cfg.get("exclude_docs")
    inline = [x.strip() for x in inline] if isinstance(inline, list) and all(isinstance(x, str) for x in inline) else None

    known_docs: set[str] = set()
    skipped: dict | None = {} if ec else None
    layers, missing, files, warnings = {}, [], [], []
    for name, lc in cfg["layers"].items():
        o, a = [], []
        for src in lc.get("original", []) or []:
            r, m = load_source(src, name, "original", min_chars, known_docs, skipped, files); o += r; missing += [(name, x) for x in m]
        for src in lc.get("augmented", []) or []:
            r, m = load_source(src, name, "augmented", min_chars, known_docs, None, files); a += r; missing += [(name, x) for x in m]
        layers[name] = {"orig": o, "aug": a}
    for f in files:                              # 入力の中身の記録 (sha256)。学習コンソールの SoG の出力は .sog.json と照らす
        path = f.pop("path")
        f["sha256"] = _sha256(path)
        sc = sog_sidecar(path, f["sha256"]) if f["role"] != "original" else None
        if sc:
            f["sog"] = sc
            if not sc["readable"]:
                warnings.append(f"SoG の出力 {f['file']} の {sc['file']} を読み込めない。")
            elif sc["complete"] is not True:
                warnings.append(f"SoG の出力 {f['file']} は全件の出力ではない ({sc['file']} の result.complete が true でない)。")
            if sc.get("sha256_match") is False:
                warnings.append(f"SoG の出力 {f['file']} の中身が {sc['file']} の記録と違う (出力の後に変更されている)。")

    # 同じ組の SoG が複数の出力にあれば、1 つの出力の分だけを使う
    sog_dups, dup_pairs, dup_warnings = dedup_sog(layers, files)
    warnings += dup_warnings

    # 評価用の除外文書: 文書 ID をコーパスと照らす (文書 ID に空白を含むコーパスのため、行全体が文書 ID の行は分けない)
    holdout = dict(files=[], inline=None)
    excl: set[str] = set()
    sources = []
    for L in lists:
        try:
            ids = H.read_doc_list(L["path"], known_docs)
        except (OSError, UnicodeError) as exc:
            holdout_warnings.append(f"指定された評価用の除外文書の一覧 {L['path']} を読み込めない ({_reason(exc)})。")
            continue
        sources.append((f"評価用の除外文書の一覧 {L['path']}", ids, L))
    if inline:
        sources.append(("設定の exclude_docs", list(dict.fromkeys(x for x in inline if x)), None))
    for what, ids, L in sources:
        matched, unknown = H.match_docs(ids, known_docs)
        rec = dict(ids=len(ids), matched=len(matched), unknown=unknown)
        if L is None:
            holdout["inline"] = rec
        else:
            holdout["files"].append(dict(path=L["path"], sha256=L["sha256"], **rec))
        if ids and not matched:
            holdout_warnings.append(f"{what} の文書 ID が 1 つもコーパスに無い ({len(ids):,} 件。例: {_examples(unknown)})。"
                                    "表記と区切りを確かめる。")
        elif unknown:
            warnings.append(f"{what} の文書 ID {len(ids):,} 件のうち {len(unknown):,} 件がコーパスに無い ({_examples(unknown)})。"
                            f"コーパスにある {len(matched):,} 件だけを除外した。")
        excl.update(matched)
    holdout["docs_matched"] = len(excl)
    if strict_holdout and holdout_warnings:
        raise SystemExit("\n".join(holdout_warnings + ["書き出していない。"]))

    def held(r):     # 取り置きの文書が 1 つでも元になっていれば外す (SoG は複数の文書をまたぐ)
        return r["doc"] in excl or any(x in excl for x in r.get("docs", []))
    for L in layers.values():
        L["excluded"] = sum(1 for r in L["orig"] + L["aug"] if held(r))
        L["orig"] = [r for r in L["orig"] if not held(r)]; L["aug"] = [r for r in L["aug"] if not held(r)]

    # 評価用のチャンク・評価の設問と重なる文章
    ev_chunks, ev_q, ec_info, eq_info = {}, {}, None, None
    n_chunks = lambda d: d["original"] + d["augmented"] + d["augmented_from_original"]   # noqa: E731  (外した本数)
    if ec:
        ev_chunks, eval_hit = exclude_eval_chunks(layers, ec, skipped)
        ec_info = dict(files=ec["files"], rule=ec["rule"], eval_rows=len(ec["texts"]), eval_hit=eval_hit,
                       excluded={k: n_chunks(v) for k, v in ev_chunks.items()})
    if eq:
        ev_q, summary = exclude_eval_questions(layers, eq)
        eq_info = dict(files=eq["files"], threshold=eq["threshold"], ngram=eq["ngram"], questions=len(eq["texts"]),
                       excluded={k: sum(v.values()) for k, v in ev_q.items()}, **summary)

    # トークン数。系列長を超える SoG は使わない (分けると問いと答えが別の系列に入り、切ると答えが落ちる)
    for name, L in layers.items():
        for part in (L["orig"], L["aug"]):
            for r, n in zip(part, counter.count([r["text"] for r in part])):
                r["n"] = n
        n0 = len(L["orig"]) + len(L["aug"])
        L["orig"] = [r for r in L["orig"] if not (_is_sog(r) and r["n"] > max_len)]
        L["aug"] = [r for r in L["aug"] if not (_is_sog(r) and r["n"] > max_len)]
        L["sog_too_long"] = n0 - len(L["orig"]) - len(L["aug"])
        if L["sog_too_long"]:
            warnings.append(f"{name} の層: 系列長 ({max_len:,} トークン) を超える SoG の文章 {L['sog_too_long']:,} 本を使わない "
                            "(分けると問いと答えが別の系列に入るため)。")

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
        ks = lc.get("kind_share")
        unassigned: dict[str, dict] = {}
        for r in aug if ks else []:
            if kind_family(r["kind"], ks) is None:
                u = unassigned.setdefault(r["kind"], dict(rows=0, tokens=0)); u["rows"] += 1; u["tokens"] += r["n"]
        for k, u in unassigned.items():
            warnings.append(f"{name} の層: kind_share に無い種類の拡張 {k} ({u['rows']:,} 本) を使わない。"
                            "kind_share に足すか、入力に kind を書く。")
        by_kind = {}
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
            chosen_a, got_a, by_kind = pick_balanced(aug, budget - o_tok, rnd, ks, fill=bool(lc.get("kind_share_fill")))
        got = o_used + got_a
        gap = max(0, budget - got)
        n_groups = len({r["group"] for r in orig}) or 1
        avg_aug = (a_tok / len(aug)) if aug else None
        report[name] = dict(role=lc.get("role", name), budget=budget, original_available=o_tok, augmented_available=a_tok,
                            original_used=o_used, augmented_used=got_a, used=got, shortfall=gap,
                            records_original=len(chosen_o), records_augmented=len(chosen_a), duplicates_dropped=dup,
                            excluded_by_holdout=L["excluded"],
                            excluded_by_eval_chunks=n_chunks(ev_chunks[name]) if ec else 0,
                            eval_chunks=ev_chunks.get(name), excluded_by_eval_questions=sum(ev_q[name].values()) if eq else 0,
                            eval_questions=ev_q.get(name), sog_duplicates_dropped=sog_dups.get(name, 0), sog_too_long=L["sog_too_long"],
                            source_chunks=n_groups,
                            avg_tokens_per_augmented=round(avg_aug) if avg_aug else None,
                            has_augmented_source=bool(lc.get("augmented")), assumed_original=(o_tok == 0 and budget > 0 and "multiplier_of_original" in (lc.get("budget") or {})),
                            need_augmented_per_chunk=(round(gap / n_groups / (avg_aug or 450), 1) if gap and lc.get("augmented") and o_tok else 0),
                            kinds=dict(Counter(r["kind"] for r in chosen_o + chosen_a)),
                            by_kind=by_kind, kind_share_fill=bool(lc.get("kind_share_fill")), unassigned_kinds=unassigned)
        if gap > budget * 0.01:
            short.append(name)
        selected[name] = chosen_o + chosen_a
    info = dict(budgets=budgets, missing_inputs=missing, short_layers=short, tokenizer=counter.mode,
                total_target=int(cfg["total_tokens"]), total_used=sum(v["used"] for v in report.values()),
                holdout_warnings=holdout_warnings, config_problems=bad, eval_problems=eval_problems, warnings=warnings,
                holdout=holdout, exclude_chunks=ec_info, exclude_eval_questions=eq_info, sog_duplicates=dup_pairs,
                input_files=files)
    if short and not allow_short and verbose is not None:
        info["blocked"] = True
    return selected, report, info


# ---------- 詰め込みと書き出し ----------
def split_long(recs: list[dict], max_len: int, counter: Counter_, keep_blank_lines: bool = False) -> tuple[list[dict], int]:
    """系列長を超える 1 本の文章を、行 (無ければ文) の切れ目で max_len 以下に分ける。返すのは (レコード, 分けた本数)。
    分けないと学習側で系列長より後ろが切り捨てられる (Web の長い文章を使うリプレイで起きる)。
    分けた断片には空行 (空白だけの行を含む) を入れない (従来と同じ)。keep_blank_lines (設定の pack.keep_blank_lines) が true の
    ときは、空行を段落の区切りとして残す (分けた断片の先頭と末尾の空行だけを除く)。
    SoG (kind が sog で始まる) は分けない (問いと答えが別の系列に入るため。系列長を超えるものは select で外している)"""
    out, n_split = [], 0
    for r in recs:
        if r["n"] <= max_len or _is_sog(r):
            out.append(r); continue
        units = r["text"].split("\n")
        if not keep_blank_lines:
            units = [u for u in units if u.strip()]
        if sum(1 for u in units if u.strip()) < 2:
            units = [u for u in re.split(r"(?<=[。.!?！？])", r["text"]) if u.strip()]
        ns = counter.count(units)
        cur, cn, pieces = [], 0, []
        for u, n in zip(units, ns):
            if cur and cn + n + 1 > max_len:
                pieces.append(cur); cur, cn = [], 0
            cur.append(u); cn += n + 1
        if cur:
            pieces.append(cur)
        n_split += 1
        for p in pieces:
            a, b = 0, len(p)
            while a < b and not p[a].strip():
                a += 1
            while b > a and not p[b - 1].strip():
                b -= 1
            if a < b:
                out.append({**r, "text": "\n".join(p[a:b])})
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
        elif r["shortfall"] and not r["original_available"]:
            note.append(f"拡張が約 {fmt(r['shortfall'])}トークン足りない (原文が無いので、1 チャンクあたりの本数は出せない)")
        elif r["shortfall"]:
            note.append(f"拡張があと 1 チャンクあたり約 {r['need_augmented_per_chunk']} 本要る (チャンク {r['source_chunks']:,} 個、1 本 約 {r['avg_tokens_per_augmented'] or 450} トークンとして)")
        lack = {k: v["quota"] - v["used"] for k, v in (r.get("by_kind") or {}).items() if v["quota"] > v["used"]}
        if r["shortfall"] and lack:
            note.append("種類ごとの不足 " + "、".join(f"{k} 約 {fmt(n)}" for k, n in lack.items())
                        + ("" if r.get("kind_share_fill") else " (ほかの種類では埋めない)"))
        if r["excluded_by_holdout"]:
            note.append(f"取り置きで除外 {r['excluded_by_holdout']:,} 件")
        if r.get("excluded_by_eval_chunks"):
            d = r["eval_chunks"]
            note.append(f"評価用のチャンクとの重なりで除外 {r['excluded_by_eval_chunks']:,} 件 (原文 {d['original']:,}・"
                        f"拡張 {d['augmented'] + d['augmented_from_original']:,})")
        if r.get("excluded_by_eval_questions"):
            note.append(f"評価の設問と似た問いで除外 {r['excluded_by_eval_questions']:,} 件")
        if r.get("sog_duplicates_dropped"):
            note.append(f"別の出力と同じ組の SoG {r['sog_duplicates_dropped']:,} 本を除外")
        if r.get("sog_too_long"):
            note.append(f"系列長を超える SoG {r['sog_too_long']:,} 本を除外")
        if r["duplicates_dropped"]:
            note.append(f"重複 {r['duplicates_dropped']:,} 件を除外")
        print(f"{name:<10}{fmt(r['budget']):>12}{fmt(r['original_available']):>12}{fmt(r['augmented_available']):>13}"
              f"{fmt(r['used']):>12}{fmt(r['shortfall']):>12}  {'。'.join(note)}")
    print(f"{'計':<10}{fmt(info['total_target']):>12}{'':>12}{'':>13}{fmt(info['total_used']):>12}"
          f"{fmt(info['total_target'] - info['total_used']):>12}")
    for layer, p in info["missing_inputs"]:
        print(f"  ! 入力が見つからない ({layer}): {p}")
    for w in info.get("config_problems", []):
        print(f"  ! {w}この設定のまま計算した (build では停止する)。")
    for w in info.get("holdout_warnings", []):
        print(f"  ! {w}この一覧の文書を除外せずに計算した (build では停止する)。")
    for w in info.get("eval_problems", []):
        print(f"  ! {w}この指定による除外をせずに計算した (build では停止する)。")
    for w in info.get("warnings", []):
        print(f"  ! {w}")
    hd = info.get("holdout") or {}
    parts = [f"{Path(x['path']).name} ({x['ids']:,} 件、コーパスにある {x['matched']:,} 件)" for x in hd.get("files", [])]
    if hd.get("inline"):
        parts.append(f"設定の exclude_docs ({hd['inline']['ids']:,} 件、コーパスにある {hd['inline']['matched']:,} 件)")
    print("評価用の除外文書: " + ("、".join(parts) if parts else "なし"))
    ec = info.get("exclude_chunks")
    if ec:
        rule = {k: ("使わない" if v is None else v) for k, v in ec["rule"].items()}
        print("評価用のチャンクの除外: " + "、".join(f"{Path(x['path']).name} ({x['rows']:,} 件)" for x in ec["files"])
              + f"。重なりのある評価用のチャンク {ec['eval_hit']:,} 件 (判定: 文章の側の割合 {rule['min_share']}・"
              f"続けて同じ字数 {rule['min_span']}・評価用のチャンクの側の割合 {rule['min_contain']})")
    else:
        print("評価用のチャンクの除外: なし")
    eq = info.get("exclude_eval_questions")
    if eq:
        aux = eq.get("text_overlap")
        print("評価の設問の除外: " + "、".join(f"{Path(x['path']).name} ({x['rows']:,} 問)" for x in eq["files"])
              + f"。問いの行 {eq['question_lines']:,} 行を照らし、似た問いのある設問 {eq['eval_hit']:,} 問 (閾値 {eq['threshold']:g})"
              + (f"。参考: 問いの行が無く、設問の本文の大半を含む拡張 {sum(aux.values()):,} 本 (外さない)" if aux else ""))
    else:
        print("評価の設問の除外: なし")


def cmd_plan(a):
    cfg = load_config(a.config)
    _, report, info = select(cfg, Counter_(cfg.get("tokenizer") if isinstance(cfg, dict) else None),
                             allow_short=True, strict_holdout=False)
    print_report(report, info)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"report": report, "info": info}, fh, ensure_ascii=False, indent=1)


_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def git_version(root: Path) -> tuple[str | None, str | None]:
    """リポジトリの HEAD のコミットと参照 (ブランチ)。処理用のイメージには git が無いので、まず .git を直接読む。
    読めなければ git を呼び、それも無ければ環境変数 CPT_GIT_COMMIT。どれも無ければ (None, None)"""
    try:
        g = root / ".git"
        if g.is_file():                                   # git worktree など: 「gitdir: <場所>」
            g = (root / g.read_text(encoding="utf-8").split(":", 1)[1].strip()).resolve()
        common = g
        if (g / "commondir").is_file():
            common = (g / (g / "commondir").read_text(encoding="utf-8").strip()).resolve()
        head = (g / "HEAD").read_text(encoding="utf-8").strip()
        ref, sha = None, head
        if head.startswith("ref:"):
            ref, sha = head[4:].strip(), None
            for base in (g, common):
                if (base / ref).is_file():
                    sha = (base / ref).read_text(encoding="utf-8").strip()
                    break
            if sha is None and (common / "packed-refs").is_file():
                for line in (common / "packed-refs").read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref:
                        sha = parts[0]
                        break
        if sha and _SHA.fullmatch(sha):
            return sha, ref
    except (OSError, IndexError, UnicodeError):
        pass
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if _SHA.fullmatch(sha):
            return sha, None
    except OSError:
        pass
    env = os.environ.get("CPT_GIT_COMMIT", "").strip()
    return (env or None), None


def _write_atomic(path: Path, write) -> None:
    """一時名に書いてから置き換える (途中で止まっても、書きかけのファイルが正式の名前で残らない)"""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        write(fh)
    os.replace(tmp, path)


def cmd_build(a):
    out = Path(a.out)
    if out.exists() and not out.is_dir():
        raise SystemExit(f"出力先 {out} はファイルである (書き出していない)。")
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        raise SystemExit(f"出力先 {out} は既に存在する。別の出力先を指定するか、--overwrite で上書きする (書き出していない)。")
    cfg = load_config(a.config)
    counter = Counter_(cfg.get("tokenizer") if isinstance(cfg, dict) else None)
    selected, report, info = select(cfg, counter, allow_short=a.allow_short)
    print_report(report, info)
    if info["short_layers"] and not a.allow_short:
        raise SystemExit(f"量が足りない層がある: {info['short_layers']}。拡張を足すか、--allow-short で続行する (書き出していない)")
    # 上書き: 前の manifest.json を最初に消す (途中で止まったときに、前の manifest と中身が食い違わないように)。by_layer も空にする
    for p in [out / "manifest.json", out / "train.jsonl"] + sorted((out / "by_layer").glob("*.jsonl")) + sorted(out.glob("*.tmp")):
        p.unlink(missing_ok=True)
    (out / "by_layer").mkdir(parents=True, exist_ok=True)
    pc = cfg.get("pack") or {}
    max_len, sep = int(pc.get("max_seq_len", 2048)), pc.get("separator", "\n\n")
    keep_blank = pc.get("keep_blank_lines") is True
    sep_n = counter.count([sep])[0]
    seed = int(cfg.get("seed", 42))
    seqs, layer_stats = [], {}
    for li, (name, recs) in enumerate(selected.items()):
        n_split = 0
        if pc.get("enabled", True) and pc.get("split_long", True):
            recs, n_split = split_long(recs, max_len, counter, keep_blank_lines=keep_blank)
            selected[name] = recs
        with open(out / "by_layer" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps({k: r[k] for k in ("text", "layer", "role", "kind", "doc", "docs", "file", "n")}, ensure_ascii=False) + "\n")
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
    _write_atomic(out / "train.jsonl", lambda fh: fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in seqs))
    tot = sum(v["tokens"] for v in layer_stats.values()) or 1
    for k, v in layer_stats.items():
        v["share"] = round(v["tokens"] / tot, 4)
    commit, ref = git_version(ROOT)
    warnings = list(info["warnings"])
    if not commit:
        warnings.append("git の版を取得できない (manifest.json の git_commit は null)。")
        print(f"  ! {warnings[-1]}")
    max_tok = max((x["n_tokens"] for x in seqs), default=0)
    # 学習側 (llm-trainer の train.py) の読み方ごとに要る data.max_length。n_tokens は特殊トークンを含まない。
    # rows は行の終わりに EOS を足し、false は tokenizer の既定の特殊トークン (事前学習版のトークナイザは BOS) を付けて切る
    need_len = dict(pack_false=max_tok, pack_false_bos=max_tok + 1, pack_rows=max_tok + 1)
    manifest = dict(name=cfg.get("name"), config=os.path.abspath(a.config),
                    config_sha256=_sha256(a.config), git_commit=commit, git_ref=ref,
                    code_sha256={str(Path(p).relative_to(ROOT)): _sha256(p) for p in (Path(__file__).resolve(), Path(H.__file__).resolve())},
                    seed=seed, tokenizer=info["tokenizer"], total_target=info["total_target"],
                    sequences=len(seqs), tokens=tot, layers=layer_stats, selection=report,
                    missing_inputs=info["missing_inputs"], allow_short=bool(a.allow_short), short_layers=info["short_layers"],
                    inputs={n: dict(Counter(r["file"] for r in recs)) for n, recs in selected.items()},
                    input_files=info["input_files"], holdout=info["holdout"], exclude_chunks=info["exclude_chunks"],
                    exclude_eval_questions=info["exclude_eval_questions"], sog_duplicates=info["sog_duplicates"],
                    pack=dict(enabled=bool(pc.get("enabled", True)), max_seq_len=max_len, separator=sep,
                              split_long=bool(pc.get("split_long", True)), keep_doc_order=bool(pc.get("keep_doc_order", True)),
                              keep_blank_lines=keep_blank, max_tokens=max_tok, max_length_needed=need_len,
                              trainer="1 行を 1 サンプルとして読む (llm-trainer の data.pack: false か rows)。data.max_length は "
                                      "max_tokens (系列の n_tokens の最大) 以上にする。rows は行の終わりに EOS を足すので +1、"
                                      "false で BOS を付ける事前学習版のトークナイザは +1 (max_length_needed)"),
                    warnings=warnings,
                    rights={n: dict(Counter(str(r.get("rights")) for r in recs)) for n, recs in selected.items()})
    # manifest.json は最後に書く (これがあれば書き出しが終わっている)
    _write_atomic(out / "manifest.json", lambda fh: json.dump(manifest, fh, ensure_ascii=False, indent=1))
    print(f"\n書き出し: {out}/train.jsonl  系列 {len(seqs):,} 本・{fmt(tot)}トークン")
    for k, v in layer_stats.items():
        print(f"  {k:<10} 系列 {v['sequences']:>8,} 本  {fmt(v['tokens']):>10}  割合 {v['share'] * 100:5.1f}%  詰まり具合 {v['fill'] * 100:.0f}%"
              + (f"  長い文章を分けた {v['long_texts_split']:,} 本" if v["long_texts_split"] else "")
              + (f"  系列長を超える 1 本物 {v['over_max_len']:,}" if v["over_max_len"] else ""))
    print(f"系列長 (pack.max_seq_len): {max_len:,} トークン。系列の n_tokens の最大: {max_tok:,} トークン"
          + ("" if counter.tok is not None else " (トークン数は見積りである)"))
    print(f"学習の設定: data.pack は false か rows (1 行を 1 サンプルとして読む)。data.max_length は、false では {need_len['pack_false']:,} 以上 "
          f"(BOS を付ける事前学習版のトークナイザでは {need_len['pack_false_bos']:,} 以上)、rows では EOS の分を足して "
          f"{need_len['pack_rows']:,} 以上にする。")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--config", required=True); p.add_argument("--json", default=""); p.set_defaults(fn=cmd_plan)
    b = sub.add_parser("build"); b.add_argument("--config", required=True); b.add_argument("--out", required=True)
    b.add_argument("--allow-short", action="store_true", help="量が足りない層があっても、あるだけ使って書き出す")
    b.add_argument("--overwrite", action="store_true", help="既存の出力先に上書きする (前の train.jsonl・manifest.json・by_layer は消す)")
    b.set_defaults(fn=cmd_build)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
