# -*- coding: utf-8 -*-
"""SoG の参照リンク: 文書をまたぐ参照を規則で読み、参照元と参照先のチャンクの組を作る (2026-12-20)。

規則は sog_refs/chunk_reference_rules.py にある。Graph Builder から写したファイルで、中身は変更しない (写した元は
sog_refs/SOURCE.json)。実行時に Graph Builder もデータベースも LLM も使わず、標準ライブラリだけで動く。

規則だけでは、単位の付かない節番号 (「SDB-A501 の 5 による」の 5) を項の番号として読まない。そこで、規則に渡す前に
「5 項」と読み替える。読み替えるのは、入力の文書の目録にある文書番号の直後に限る (mark_sections)。
文書番号の形は規則が入力から作る目録に従うので、文書の種類ごとの設定は要らない。

使い方: build(C, held, skip_chunks=評価用のチャンクと重なるチャンクの番号) が組と一覧を返し、write_graph が
sog_graph.py select の入力の形で書き出す。
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sog_refs"))
import chunk_reference_rules as CR  # noqa: E402

if __package__:
    from . import holdout as H
else:
    import holdout as H  # noqa: E402

TAG = "_ref"                    # sog_graph.py select に渡すタグ
UNIT = " 項"
_N = r"[1-9]\d{0,2}"
_JOIN = r"[ ]?(?:" + CR.SEP + "|" + CR.RANGE + r")[ ]?"
_TAIL = r"(?:" + CR.CUE + r"|に|の(?![ ]?間)|を|で|は|が|と|も|から|まで|及び|又は|並びに|若しくは|および|または|[、。,)」』|]|$)"
# 「の」の直後の「5」「5 及び 6」「5 から 7 まで」。後ろに助詞・参照の語・区切り・短い括弧書きが続くものだけを読む。
# 数量 (「5 件」「5 から 10 mm」「2、3 倍」) は節番号ではない。範囲や並列の途中までを節番号として読まないよう、後ろに続く番号も見る
_BARE = re.compile(r"(?P<last>" + _N + r"(?:" + _JOIN + _N + r")*)(?!" + _JOIN + r"\d+(?![\d.\-]|[ ]?(?:項|節|章|条)))"
                   r"(?=[ ]?(?:\([^()\n]{1,40}\)[ ]?)?" + _TAIL + ")", re.M)
# 文書番号の後に番号が書いてあるのに読めなかった参照を、一覧に出すための形 (改行・「第 2 項」・「(2)」・「§2」など)
_NUMBERED = re.compile(r"\s*(?:の\s*(?:第|項番|[(「§])?\s*|(?:第|項番|§)\s*)(?P<n>\d+(?:[.\-]\d+)*)|\s+(?P<m>\d+(?:[.\-]\d+)*)(?=[ ]?(?:項|節|" + CR.CUE + "))")


def check_input(C: list) -> list[str]:
    """入力の形の誤り (先頭の 3 件まで)。空なら使える。"""
    bad = []
    for i, c in enumerate(C):
        if not isinstance(c, dict) or not isinstance(c.get("text"), str) or not c["text"].strip():
            bad.append(f"{i + 1} 行目に text (本文) がない")
        elif not isinstance(c.get("doc"), str) or not c["doc"]:
            bad.append(f"{i + 1} 行目に doc (文書番号または文書名) がない")
        if len(bad) >= 3:
            break
    if not bad and len({c["doc"] for c in C}) < 2:
        bad.append("文書が 1 つしかない。SoG は文書間の参照関係を使用するため、2 文書以上が必要である")
    return bad


def load_corpus(path) -> list[dict]:
    C = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    C.append(json.loads(line))
                except ValueError:
                    raise ValueError(f"{n} 行目を JSON として読み込めない") from None
    bad = check_input(C)
    if bad:
        raise ValueError("。".join(bad))
    return C


def load_holdout(path, docs) -> set[str]:
    """評価用に取り置く文書の一覧 (1 行に 1 文書。doc の値で書く)。パスが空なら空の集合。
    読み方は組み立てと sog_graph.py と同じ holdout.read_doc_list に従う: BOM 付きのファイルも読み、空行と # で始まる注記の行を
    読み飛ばし、空白に続く # から行末までを注記として除く。1 行に空白・「,」・「、」で区切って複数書いてもよい。
    docs (コーパスの文書 ID の集合) は必須。空白や「,」を含む文書 ID の行を、区切らずに 1 文書として読むため
    (渡さないと「AB 104」が「AB」と「104」に分かれ、その文書が除外されない)。"""
    if docs is None:
        raise TypeError("load_holdout には、コーパスの文書 ID (docs) を渡す。")
    return set(H.read_doc_list(path, docs)) if path else set()


def doc_names(C: list[dict]) -> dict[str, str]:
    """文書 (doc) → 規則に渡す文書名。規則は文書名から文書の番号と名称の両方を読むので、doc と title に分かれていれば両方を渡す。
    doc が文書番号なら「番号 題名」、doc が「02_boiler」のような管理用の名前なら題名だけにする (管理用の名前は本文に出ない)。
    同じ文書名になる文書が複数あるときは区別できないので、doc のままにする。"""
    out = {}
    for c in C:
        d, title = c["doc"], (c.get("title") or "").strip()
        if d in out:
            continue
        codes = [t for _, _, t in CR.code_tokens(unicodedata.normalize("NFKC", d)) if CR.strict_code(t)]
        if not title or title == d:
            out[d] = d
        else:
            out[d] = f"{codes[0]} {title}" if codes and codes[0] not in unicodedata.normalize("NFKC", title) else title
    n = collections.Counter(out.values())
    return {d: t if n[t] == 1 else d for d, t in out.items()}


def to_rows(C: list[dict], idx: list[int]) -> list[dict]:
    """規則の入力の形にする。id はコーパスの行の番号。規則は fileName から拡張子を除いたものを文書名とみなすので、
    文書名の中の「.」で切れないように拡張子を付け、「/」は全角にする。"""
    names, pos, rows = doc_names(C), collections.Counter(), []
    for i in idx:
        d = C[i]["doc"]
        pos[d] += 1
        rows.append({"id": str(i), "fileName": names[d].replace("/", "／") + ".md", "position": pos[d], "text": C[i]["text"],
                     "section": C[i].get("section")})
    return rows


def after_code(cat, c, e: int, doc: str) -> int:
    """文書番号の後ろの、括弧書き・カギ括弧の題名・その文書の名称を読み飛ばした位置 (「AB-101（規程名）の 2」の「の」の手前)。"""
    for name in sorted(cat.names.get(doc, ()), key=len, reverse=True):
        m = re.compile("[ ]?" + CR._spaced(name)).match(c.norm, e)
        if m:
            e = m.end()
            break
    m = re.compile(r"[ ]?(?:\([^()\n]{1,40}\))?[ ]?(?:[「『][^」』\n]{1,60}[」』])?").match(c.norm, e)
    return m.end()


def mark_sections(rows: list[dict], cat=None) -> tuple[list[dict], int]:
    """目録にある文書番号の後の、単位の付かない節番号に「項」を付ける。(書き換えた入力, 付けた数)。元の rows は変えない。"""
    cat, out, n = cat or CR.Catalogue(rows), [], 0
    for row in rows:
        c = CR.Chunk(row)
        cuts = []
        for s, e, tok in CR.code_tokens(c.norm):
            doc = cat.resolve_code(tok)
            if doc in (None, "?"):
                continue
            no = re.compile(r"[ ]?の[ ]?").match(c.norm, after_code(cat, c, e, doc))
            m = _BARE.match(c.norm, no.end()) if no else None
            if m:
                cuts.append(c.idx[m.end("last") - 1] + 1)     # 正規化した文字列の位置を、元の本文の位置に戻す
        body, cuts = c.body, sorted(set(cuts))
        for p in reversed(cuts):
            body = body[:p] + UNIT + body[p:]
        n += len(cuts)
        out.append({**row, "text": c.raw[:len(c.raw) - len(c.body)] + body, "added": [p + k * len(UNIT) for k, p in enumerate(cuts)]})
    return out, n


def original_quote(row: dict, quote: str) -> str:
    """読み替えた本文から取った引用を、足した「項」を除いて元の本文の文字に戻す。"""
    body = CR.Chunk(row).body
    at = body.find(quote)
    for p in reversed([p - at for p in row.get("added", ()) if at >= 0 and at <= p < at + len(quote)]):
        quote = quote[:p] + quote[p + len(UNIT):]
    return quote


def label(c: dict) -> str:
    """組の表示名。「SDB-A501 の 5. 常用上限圧」。見出しが無ければ文書だけ。"""
    sec, name = (c.get("section") or "").split(" > "), c.get("title") or c["doc"]
    return f"{name} の {sec[-1]}" if len(sec) > 1 and (len(sec) > 2 or sec[-1].startswith("第")) else name


def unread(rows: list[dict], cat, refs: list[dict]) -> list[dict]:
    """別の文書の番号の後に場所の番号が書いてあるのに、参照として読めていない箇所。画面の一覧で、読めない書き方に気付けるようにする。"""
    seen = collections.defaultdict(set)                       # (参照元, 参照先の文書) → 規則が場所として読んだ番号
    for r in refs:
        if r["level"] == "chunk" or r["reason"]:
            seen[r["source"], r["target_doc"]] |= set(re.findall(r"\d+", unicodedata.normalize("NFKC", r["locator"])))
    out = []
    for row in rows:
        c = CR.Chunk(row)
        quoted = [m.span("name") for m in CR.QUOTE_RX.finditer(c.norm)]
        for s, e, tok in CR.code_tokens(c.norm):
            doc = cat.resolve_code(tok)
            if doc in (None, "?", row["fileName"]):
                continue
            m = _NUMBERED.match(c.norm, after_code(cat, c, e, doc)) or _NUMBERED.match(c.norm, e)
            num = (m["n"] or m["m"]) if m else None
            if not num or set(re.findall(r"\d+", num)) & seen[row["id"], doc]:
                continue
            inside = any(a <= s < b for a, b in quoted)
            out.append({"source": int(row["id"]), "quote": c.quote(s, min(m.end(), len(c.norm))), "target": tok, "locator": num, "quoted": inside,
                        "reason": "かぎ括弧内の参照は抽出の対象外" if inside else "文書番号に続く番号を節番号と判定できない"})
    return out


def build(C: list[dict], held: set[str] = frozenset(), mark: bool = True, skip_chunks=frozenset()) -> dict:
    """参照リンクを作る。取り置く文書 (held) は、参照元にも参照先にも使わない。目録には含める
    (除くと、取り置いた「AB-101-2」への参照が、番号の似た「AB-101」への参照と読まれるため)。
    skip_chunks (コーパスの行の番号。評価用のチャンクと本文が重なるチャンク) も、取り置く文書のチャンクと同じく、参照元にも
    参照先にも使わず、目録には含める。組 (pairs・links) は、これらのチャンクを参照元にも参照先にも持たない。これらのチャンクの
    中の参照と読み替えは、一覧 (unresolved) にも件数の内訳 (marked・document_only・external・to_held) にも数えない。
    これらのチャンクへの参照も、一覧と内訳に加えない (to_held にも数えない)。読み替えの件数 (marked) は読み替えたチャンクで
    数えるので、ほかのチャンクの中の読み替えは、参照先がこれらのチャンクでも数える (取り置く文書への参照と同じ)。
    対象のチャンク (idx)・文書の数 (docs)・組の通るチャンクの数 (covered) からも除く。既定 (空) では従来と同じ結果になる。

    pairs       1 ホップの組 [{a, b, quote}]。向きだけが違う組は 1 つにまとめる
    unresolved  別の文書への参照のうち、チャンクに結べなかったもの [{source, quote, target, locator, reason}]
    """
    skip = frozenset(skip_chunks)
    rows = to_rows(C, list(range(len(C))))
    # 規則は fileName 単位で索引を作る。別文書が同じ索引に入る前に衝突を検出する。
    names = {}
    for r in rows:
        doc = C[int(r["id"])]["doc"]
        other = names.setdefault(r["fileName"], doc)
        if other != doc:
            raise ValueError(f"文書「{other}」と「{doc}」の表記を変換すると同名になる。文書番号または題名を区別できるようにする")
    # 除外は常に元の行の doc (と行の番号) で判定する。目録には除外文書と除外するチャンクも残す。
    allowed = {i for i, c in enumerate(C) if c["doc"] not in held and i not in skip}
    cat, used, marked = CR.Catalogue(rows), [r for r in rows if int(r["id"]) in allowed], 0
    given = rows
    if mark:
        given, _ = mark_sections(rows, cat)
        marked = sum(len(r["added"]) for r in given if int(r["id"]) in allowed)
    res, by_id = CR.find_references(given), {r["id"]: r for r in given}
    refs = [{**r, "quote": original_quote(by_id[r["source"]], r["quote"])} for r in res["references"] if int(r["source"]) in allowed]
    links, uniq = {}, {}
    for r in refs:
        for t in r["targets"]:
            a, b = int(r["source"]), int(t["id"])
            if a in allowed and b in allowed and C[a]["doc"] != C[b]["doc"]:
                links.setdefault((a, b), r["quote"])
    for (a, b), q in sorted(links.items(), reverse=True):     # 双方向の組は、参照元の番号が小さい方を残す
        uniq[tuple(sorted((a, b)))] = {"a": a, "b": b, "quote": q}
    pairs = sorted(uniq.values(), key=lambda p: (p["a"], p["b"]))
    unresolved, n_doc_only, n_external, n_held = unread(used, cat, refs), 0, 0, 0
    n_doc_only -= sum(not u.pop("quoted") for u in unresolved)      # 読めない番号の付いた参照は、規則では文書だけの参照になる。二重に数えない
    for r in refs:
        if r["scope"] == "external":
            n_external += 1
        elif r["scope"] == "other_document" and names[r["target_doc"]] in held:
            n_held += 1
        elif r["level"] == "document" and not r["reason"]:
            n_doc_only += 1                                   # 「SDB-A501 による」のように、場所を書いていない参照
        elif (r["scope"] == "other_document" and r["level"] == "document") or r["scope"] is None:
            unresolved.append({"source": int(r["source"]), "quote": r["quote"], "target": r["target_document"] or names.get(r["target_doc"], ""),
                               "locator": r["locator"], "reason": r["reason"]})
    return {"idx": [int(r["id"]) for r in used], "docs": len({r["fileName"] for r in used}), "marked": marked, "version": res["version"],
            "links": sorted(links), "pairs": pairs, "covered": len({i for p in pairs for i in (p["a"], p["b"])}),
            "unresolved": sorted(unresolved, key=lambda u: u["source"]), "document_only": max(0, n_doc_only), "external": n_external, "to_held": n_held}


def write_graph(work: Path, C: list[dict], g: dict) -> int:
    """sog_graph.py select と生成が読む形で書き出す。経路の数を返す。"""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    with open(work / f"paths{TAG}_h1.jsonl", "w", encoding="utf-8") as fh:
        for k, p in enumerate(g["pairs"]):
            names = [C[p["a"]].get("title") or C[p["a"]]["doc"], label(C[p["b"]])]
            fh.write(json.dumps({"pid": f"h1{TAG}-{k:06d}", "hop": 1, "chunks": [p["a"], p["b"]], "entities": names, "labels": names,
                                 "docs": [C[p["a"]]["doc"], C[p["b"]]["doc"]], "link": "ref"}, ensure_ascii=False) + "\n")
    for name, value in ((f"graph_stats{TAG}.json", {"対象のチャンク": len(g["idx"])}),
                        (f"entity_chunks{TAG}.json", {"chunks": {}, "labels": {}})):
        (work / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return len(g["pairs"])


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rules_info() -> dict:
    """写した規則の版と、写しが書き換わっていないかの確認に使うハッシュ。"""
    src = json.loads((HERE / "sog_refs" / "SOURCE.json").read_text(encoding="utf-8"))
    return {"rule_version": CR.RULE_VERSION, "commit": src["commit"], "sha256": sha256(CR.__file__), "unchanged": sha256(CR.__file__) == src["sha256"]}
