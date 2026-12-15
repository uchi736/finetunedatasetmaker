#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主のコーパス (ダミーの社内規定) の事実の台帳を読み、生成の前に機械的に点検する (2026-11-21)。LLM は使わない。

台帳 = data/dummy_main/world.yaml (世界の設定) + data/dummy_main/ledger/*.yaml (文書ごとの事実)。

点検すること:
  形     … 文書番号の形、事実の id の重複、項の番号の重複、改正の記号と日付の並び、改正後の値が今の値と合うか
  参照   … 参照の先の文書・項・事実が実在するか。参照を先まで再帰的にたどり、必ず値のある事実で終わるか
           (途中で循環しないか、値を書かない事項で終わらないか)
  上書き … 系列別の規定からだけ行っているか。同じ事実を同じ系列で 2 か所から上書きしていないか。
           上書きを当てはめたあとの値が、系列ごとに 1 つに決まるか
  衝突   … 同じ主語の値が、上書き・再掲の関係なしに 2 つの文書にないか
  委ね   … 委ねる先が世界の設定の「手元に無い文書」にあるか。書かないと決めた事項に値を置いていないか

  python3 scripts/dummy/ledger.py check [--root data/dummy_main] [--json out.json]
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import re
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REV_LETTERS = [c for c in "ABCDEFGHJKLMNPQRSTUVWXYZ"]      # I と O は使わない
# 点検で「数値 + 単位」として扱う単位 (長いものを先に並べる)。個・点・台のような物の数え方は、地の文に普通に出るので入れない
UNITS = (r"kg/m2s|mg/m3N|g/m3N|kW/m3|kW/m2|kN/m2|W/m2K|W/m2|W/mK|W/m|kJ/mm|kg/m3|kg/h|mg/L|L/min|L/h|g/m2|m/s|t/h|MPa|kPa|Pa|MΩ|Ω|kV|kW|kN|kg|mm|μm|cm|m3|m2|mL|ms|dB|Hz|lx|HV|HB|ppm"
         r"|°C|%|倍|分|年|回|本|箇所|時間|秒|か月|稼働日|日|度|m|t|N|K|A|V|J")
NUM_UNIT = re.compile(rf"(?<![\d.A-Za-z])(\d+(?:\.\d+)?)({UNITS})(?![A-Za-z])")


def norm(s) -> str:
    """照合用: NFKC、空白を詰める、数字の桁区切りを外す"""
    t = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s or "")))
    return re.sub(r"(?<=\d),(?=\d{3})", "", t)


def sec_key(no: str):
    return tuple(int(x) for x in str(no).split("."))


def load_raw(root: Path) -> list[dict]:
    """ledger/ の下の YAML を全部読み、文書ごとの dict の並びで返す (試作は ledger/*.yaml、量産した分は ledger/gen/*.yaml)"""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    out = []
    for f in sorted((Path(root) / "ledger").rglob("*.yaml")):
        out += [d for d in yaml.load_all(open(f, encoding="utf-8"), Loader=loader) if d]
    return out


class Ledger:
    def __init__(self, root: Path, raw_docs: list[dict] | None = None):
        """raw_docs を渡すと、ファイルを読まずにその台帳 (読み込んだままの dict の並び) で作る (量産の途中の点検用)"""
        self.root = Path(root)
        self.world = yaml.safe_load(open(self.root / "world.yaml", encoding="utf-8"))
        self.docs: dict[str, dict] = {}
        self.facts: dict[str, dict] = {}
        self.load_errors: list[tuple] = []
        for d in (copy.deepcopy(raw_docs) if raw_docs is not None else load_raw(self.root)):
            if d["doc"] in self.docs:
                self.load_errors.append((d["doc"], "", "同じ文書番号の台帳が 2 つある"))
            self.docs[d["doc"]] = d
        for doc, d in self.docs.items():
            d.setdefault("sections", []); d.setdefault("tables", []); d.setdefault("revisions", []); d.setdefault("figures", [])
            for s in d["sections"]:
                s["no"] = str(s.pop("sec")); s.setdefault("facts", [])    # YAML では no が偽の値に化けるので、台帳の項目名は sec にしている
                for f in s["facts"]:
                    self._add(doc, s["no"], f)
            for t in d["tables"]:
                t["section"] = str(t["section"])
                for i, row in enumerate(t["rows"], 1):
                    k = t.get("key_col", 0)
                    self._add(doc, t["section"], dict(id=f"{t['id']}-{i}", type="value", subject=f"{row[k]} ({t['caption']})",
                                                      value=" / ".join(c for j, c in enumerate(row) if j != k), must=[row[k]],
                                                      cells=list(row), table=t["id"]))

            # 図: 図の中に書く値を、1 つずつ事実として持つ (id は <図の id>-<番号>)。図はどれかの項に属し、本文は「図 n」と指すだけにする
            for fg in d["figures"]:
                fg["section"] = str(fg["section"])
                for i, it in enumerate(fg.get("items", []), 1):
                    self._add(doc, fg["section"], dict(id=f"{fg['id']}-{i}", type="value", subject=f"{it['label']} ({fg['caption']})", value=str(it["value"]), figure=fg["id"]))

    def _add(self, doc, sec, f):
        if f["id"] in self.facts:
            self.load_errors.append((doc, f["id"], "事実の id が重複している"))
        self.facts[f["id"]] = dict(f, doc=doc, sec=sec)

    # ---- 項の並び (本文の節と表の節を合わせたもの) ----
    def outline(self, doc: str) -> list[tuple[str, str]]:
        d = self.docs[doc]
        items = [(s["no"], s["title"]) for s in d["sections"]] + [(t["section"], t["section_title"]) for t in d["tables"]]
        return sorted(items, key=lambda x: sec_key(x[0]))

    # ---- 参照を先まで再帰的にたどる ----
    def resolve(self, fid: str, path: tuple = ()) -> dict:
        """事実を、値のある事実までたどる。返り値 kind = value / external / error"""
        if fid in path:
            return dict(kind="error", why="参照が循環している: " + " → ".join(path + (fid,)), chain=path + (fid,))
        f = self.facts.get(fid)
        if f is None:
            return dict(kind="error", why=f"事実 {fid} が台帳に無い", chain=path + (fid,))
        chain = path + (fid,)
        t = f["type"]
        if t in ("value", "override"):
            return dict(kind="value", value=f["value"], home=fid, chain=chain)
        if t == "ref":
            return self.resolve(f.get("to_fact"), chain)
        if t == "restate":
            return self.resolve(f.get("of"), chain)
        if t == "defer":
            return dict(kind="external", external=f.get("external"), chain=chain)
        return dict(kind="error", why=f"type が不正: {t}", chain=chain)

    def effective(self, fid: str) -> dict:
        """共通の事実に、系列別の上書きを当てはめたあとの値 (系列ごと)"""
        base = self.facts[fid]
        out = {"共通": base.get("value")}
        for f in self.facts.values():
            if f["type"] == "override" and f.get("of") == fid:
                out[self.docs[f["doc"]].get("series", "?")] = f["value"]
        return out

    def doc_refs(self, doc: str) -> set[str]:
        """この文書が本文で番号を挙げてよい文書"""
        out = set()
        for f in self.facts.values():
            if f["doc"] != doc:
                continue
            if f["type"] == "ref":
                out.add(f["to"].split("#")[0])
            elif f["type"] in ("override", "restate") and f.get("of") in self.facts:
                out.add(self.facts[f["of"]]["doc"])
        for t in self.docs[doc]["tables"]:
            out |= {r.split("#")[0] for r in t.get("refs", [])}
        out.discard(doc)
        return out

    def dependents(self, doc: str) -> set[str]:
        """この文書を参照している文書 (この文書を書き直したら点検し直す相手)"""
        return {d for d in self.docs if doc in self.doc_refs(d)}

    def allowed_numbers(self, doc: str, with_history: bool = False) -> set[str]:
        """この文書の本文に出てよい「数値 + 単位」"""
        vals = []
        for f in self.facts.values():
            if f["doc"] != doc:
                continue
            if f.get("figure"):
                continue                                     # 図の中の値は、本文には書かない
            if f["type"] in ("value", "override"):
                vals += f.get("cells") or [f["value"]]
            elif f["type"] == "restate":
                r = self.resolve(f["id"])
                vals.append(r.get("value", ""))
        d = self.docs[doc]
        vals += d.get("allow", [])
        # 事項の名前 (subject) や、項・表の説明に入っている条件の数値 (「長さ 315 mm 未満の寸法」など) も、本文に出てよい
        vals += [f.get("subject", "") for f in self.facts.values() if f["doc"] == doc]
        vals += [s.get("notes", "") for s in d["sections"]] + [x for t in d["tables"] for x in (t.get("note", ""), t.get("caption", ""), " ".join(t.get("columns", [])))]
        if with_history:
            for r in d["revisions"]:
                vals += [r.get("from", ""), r.get("to", ""), r.get("note", "")]     # 改正の説明の文に入る数え方 (「1 箇所」など) も、改正来歴には出てよい
        return {m.group(0) for v in vals for m in NUM_UNIT.finditer(norm(v))}

    # ---- 台帳の点検 ----
    def check(self) -> tuple[list, list, dict]:
        E: list[tuple] = list(self.load_errors); W: list[tuple] = []
        w = self.world
        pat = re.compile(w["numbering"]["doc_pattern"] + r"$")
        ext = {x["name"] for x in w.get("external_docs", [])}
        laws = {x["name"] for x in w.get("external_docs", []) if x.get("law")}
        depth = collections.Counter()
        for doc, d in self.docs.items():
            if not pat.match(doc):
                E.append((doc, "", "文書番号の形が決まりに合わない"))
            if d.get("kind") not in ("common", "series"):
                E.append((doc, "", f"kind が不正: {d.get('kind')}"))
            if d.get("kind") == "series" and d.get("series") not in {s["id"] for s in w["series"]}:
                E.append((doc, "", f"系列が世界の設定に無い: {d.get('series')}"))
            nos = [n for n, _ in self.outline(doc)]
            for n in sorted({n for n in nos if nos.count(n) > 1}):
                E.append((doc, "", f"項の番号が重複している: {n}"))
            for n in nos:
                if "." in n and n.rsplit(".", 1)[0] not in nos:
                    E.append((doc, "", f"項 {n} の親の項が無い"))
            for fg in d["figures"]:
                if fg["section"] not in [s["no"] for s in d["sections"]]:
                    E.append((doc, fg["id"], f"図の項 {fg['section']} が、本文の項 (sections) に無い"))
                if not fg.get("items"):
                    E.append((doc, fg["id"], "図の中に書く値 (items) が無い"))
            # 改正の並び
            revs = d["revisions"]
            if [r["rev"] for r in revs] != REV_LETTERS[:len(revs)]:
                E.append((doc, "", f"改正記号が A からの順になっていない: {[r['rev'] for r in revs]}"))
            if [r["date"] for r in revs] != sorted(r["date"] for r in revs):
                E.append((doc, "", "改正の日付が古い順になっていない"))
            if not revs or revs[-1]["rev"] != d.get("rev") or revs[-1]["date"] != d.get("rev_date"):
                E.append((doc, "", "最後の改正が、表紙の改正記号・日付と合わない"))
            last = {}
            for r in revs:
                if "fact" not in r:
                    continue
                f = self.facts.get(r["fact"])
                if not f or f["doc"] != doc:
                    E.append((doc, r["fact"], f"改正 {r['rev']} が指す事実が、この文書に無い")); continue
                if norm(r["from"]) == norm(r["to"]):
                    E.append((doc, r["fact"], f"改正 {r['rev']} の前後の値が同じ"))
                if r["fact"] in last and norm(last[r["fact"]]) != norm(r["from"]):
                    E.append((doc, r["fact"], f"改正 {r['rev']} の前の値が、前の改正の後の値とつながらない"))
                last[r["fact"]] = r["to"]
            for fid, to in last.items():
                if norm(to) not in norm(self.facts[fid]["value"]):
                    E.append((doc, fid, f"改正の後の値 {to} が、今の値 {self.facts[fid]['value']} と合わない"))
        over = collections.defaultdict(list)
        for fid, f in self.facts.items():
            doc, t = f["doc"], f["type"]
            if t in ("value", "override") and not norm(f.get("value")):
                E.append((doc, fid, "値が空"))
            if t == "ref":
                tdoc, _, tsec = str(f.get("to", "")).partition("#")
                if tdoc not in self.docs:
                    E.append((doc, fid, f"参照の先の文書が台帳に無い: {tdoc}"))
                elif tsec not in [n for n, _ in self.outline(tdoc)]:
                    E.append((doc, fid, f"参照の先の項が無い: {tdoc} の {tsec}"))
                tf = self.facts.get(f.get("to_fact"))
                if not tf:
                    E.append((doc, fid, f"たどる先の事実が台帳に無い: {f.get('to_fact')}"))
                elif (tf["doc"], tf["sec"]) != (tdoc, tsec):
                    E.append((doc, fid, f"たどる先の事実 {tf['id']} は {tf['doc']} の {tf['sec']} にあり、参照の先 {f['to']} と合わない"))
                elif tdoc == doc:
                    W.append((doc, fid, "同じ文書の中の参照"))
            if t in ("ref", "restate", "override"):
                r = self.resolve(fid) if t != "override" else self.resolve(f.get("of"), (fid,))
                if r["kind"] == "error":
                    E.append((doc, fid, r["why"]))
                elif r["kind"] == "external":
                    E.append((doc, fid, f"参照の連鎖が、値を書かない事項で終わる ({r['external']} に委ねる事項): {' → '.join(r['chain'])}"))
                else:
                    depth[len(r["chain"]) - 1] += 1
            if t == "override":
                d = self.docs[doc]; b = self.facts.get(f.get("of"))
                if d.get("kind") != "series":
                    E.append((doc, fid, "上書きは系列別の規定からだけ行える"))
                if b and self.docs[b["doc"]].get("kind") != "common":
                    E.append((doc, fid, "上書きの相手が共通の規定でない"))
                if b and b["type"] != "value":
                    E.append((doc, fid, f"上書きの相手 {b['id']} が値のある事実でない"))
                if b and norm(b.get("value")) == norm(f.get("value")):
                    W.append((doc, fid, "上書きの値が、共通の値と同じ"))
                over[(f.get("of"), d.get("series"))].append(fid)
            if t == "defer" and f.get("external") not in ext:
                E.append((doc, fid, f"委ねる先が世界の設定に無い: {f.get('external')}"))
            if f.get("law") and f["law"] not in laws:
                E.append((doc, fid, f"法令の名前が世界の設定に無い: {f['law']}"))
            if t in ("value", "override"):
                for nw in w.get("never_write", []):
                    if norm(nw["topic"]) in norm(f.get("subject")):
                        E.append((doc, fid, f"書かないと決めた事項に値を置いている: {nw['topic']}"))
        for (of, series), ids in over.items():
            if len(ids) > 1:
                E.append((self.facts[ids[0]]["doc"], of, f"同じ事実を、同じ系列 ({series}) で 2 か所から上書きしている: {ids}"))
        subj = collections.defaultdict(list)
        for fid, f in self.facts.items():
            if f["type"] == "value" and not f.get("table") and not f.get("figure"):
                subj[norm(f["subject"])].append(fid)
        for s, ids in subj.items():
            if len({self.facts[i]["doc"] for i in ids}) > 1:
                E.append((self.facts[ids[0]]["doc"], ids[0], f"同じ主語の値が 2 つの文書にある (上書き・再掲の関係が無い): {ids}"))
        vals = collections.defaultdict(list)
        for fid, f in self.facts.items():
            if f["type"] in ("value", "override"):
                for m in NUM_UNIT.finditer(norm(" ".join(f.get("cells") or [f["value"]]))):
                    vals[m.group(0)].append(fid)
        for v, ids in vals.items():
            if len({self.facts[i]["doc"] for i in ids}) > 1:
                W.append(("", ids[0], f"同じ数値 {v} が 2 つ以上の文書の事実にある: {ids}"))
        kinds = collections.Counter(f["type"] for f in self.facts.values())
        info = dict(docs=len(self.docs), facts=len(self.facts), by_type=dict(kinds), chain_depth=dict(sorted(depth.items())),
                    overrides={of: self.effective(of) for (of, _s) in over},
                    doc_links=sum(len(self.doc_refs(d)) for d in self.docs))
        return E, W, info


def main():
    ap = argparse.ArgumentParser(description="事実の台帳の点検")
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
    ap.add_argument("--json")
    a = ap.parse_args()
    L = Ledger(Path(a.root))
    E, W, info = L.check()
    print(f"文書 {info['docs']} 本・事実 {info['facts']} 件 {info['by_type']}")
    print(f"参照をたどった本数 (たどった回数ごと): {info['chain_depth']} / 文書の間の参照の線 {info['doc_links']} 本")
    for of, eff in info["overrides"].items():
        print(f"上書きを当てはめた値 {of} ({L.facts[of]['subject']}): {eff}")
    for d, f, m in W:
        print(f"  注意 {d} {f}: {m}")
    for d, f, m in E:
        print(f"  NG   {d} {f}: {m}")
    print(f"== 台帳の点検: 不合格 {len(E)} 件・注意 {len(W)} 件")
    if a.json:
        json.dump(dict(errors=E, warnings=W, info=info), open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sys.exit(1 if E else 0)


if __name__ == "__main__":
    main()
