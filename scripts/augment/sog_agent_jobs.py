# -*- coding: utf-8 -*-
"""SoG の生成 (論文 3.3) を Claude Code のエージェントに書かせるための、仕事の切り分けと回収 (2026-12-18)。

sog_graph.py select が選んだ経路 (selected_h<hop>.jsonl) を読み、経路 1 本につき 1 本の文章を書かせる。
  type=cot … 段階的な推論 (論文の Chain-of-Thought。図 5)。経路のチャンクを因果の連鎖として叙述し、問いと推論つきの答えを書く
  type=cc  … 対比による明確化 (論文の Contrastive Clarifying。図 6)。使用回数の少ないエンティティの組を比べる
回収では SPA と同じ検査 (前置きの除去・数値と条番号の照合) に加え、すべての断片の文書に触れているか、
CoT の問いと答えがあるか、本文に「断片」の語が無いかを確かめる。
2026-12-23 の点検で、SoG だけの検査を足した (check_output)。思考の区切りや英文の混入、日本語で使わない文字・
中国語の語法、原文に無い文書番号・節番号・小さい数 (3 か所・2 回など)、指示文の混入、原文の丸写し、
同じ文の繰り返し、学習の 1 系列 (2,048 トークン) に収まらない長さを不採用にする。

  # 仕事を作る: 選んだ経路から、型・ホップごとの本数を指定して (または束の範囲で) 取り、1 つの仕事に K 本ずつまとめる
  python3 scripts/augment/sog_agent_jobs.py make --run data/dummy_main_v3/aug/sog/pilot \\
      --src data/dummy_main_v3/corpus_md_fig.jsonl --graph data/dummy_main_v3/aug/sog/graph \\
      --selected selected_h1.jsonl,selected_h2.jsonl,selected_ref_h1.jsonl,selected_ref_h2.jsonl --subsets 0-0 \\
      --take cot_h1=20,cot_h2=12,cc=12,ref_h1=12,ref_h2=8 --per-job 8
  python3 scripts/augment/sog_agent_jobs.py make --run .../sog/p0 --src ... --graph ... \\
      --selected selected_h1.jsonl,selected_h2.jsonl --subsets 0-1 --per-job 10
  # 回収する (何度やってもよい。済んだ鍵は飛ばす)
  python3 scripts/augment/sog_agent_jobs.py collect --run data/dummy_main_v3/aug/sog/pilot --src ...
出力: <run>/jobs/job_NNNN.md (エージェントに渡す)、<run>/out/job_NNNN/<経路>.txt (エージェントが書く)、
      <run>/sog_agent.jsonl (採用)、.rejected (不採用)、<run>/missing.json (書かれていない鍵)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import unicodedata
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import guards  # noqa: E402
import run_spa as R  # noqa: E402
from prompts import SOG_CC_RULES, SOG_COMMON, SOG_COT_RULES, SOG_LINK_RULES  # noqa: E402

SEP = "====="
TYPE_JA = {"cot": "段階的な推論 (CoT)", "cc": "対比による明確化 (CC)"}
META_WORDS = ("断片", "フラグメント", "与えられた文章")


# 常用漢字表 (2010 年) の字のうち cp932 (JIS X 0208) に無いもの。日本語の字なので通す
JOYO_NOT_CP932 = "\U00020b9f塡剝頰"


def foreign_kanji(text: str, src: str) -> list[str]:
    """漢字のうち日本語の字集合 (cp932) に無く、原文にも無いもの。常駐の LLM が簡体字 (规・设 など) を混ぜるのを拾う。
    CJK 統合漢字の拡張 A・B 以降 (cp932 に無い) も拾う。常用漢字の 𠮟・塡・剝・頰 は通す。"""
    bad = []
    for c in dict.fromkeys(text):
        if c in src or c in JOYO_NOT_CP932:
            continue
        o = ord(c)
        if 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF:
            try:
                c.encode("cp932")
            except UnicodeEncodeError:
                bad.append(c)
        elif 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x3FFFF:
            bad.append(c)
    return bad


# ---------------------------------------------------------------- SoG だけの検査 (2026-12-23 の点検で追加)
# SPA と共有の検査 (guards.verify・run_spa.clean_output) は変えず、SoG の生成文にだけ足す。
# 閾値は 12/20 の試作 (Qwen4、採用 13 本・不採用 7 本)、12/18 の試作 (Claude、55 本)、架空の規定の原文 2,802 チャンクで測って決めた。

# 学習の 1 系列 (max_length 2,048 トークン) から BOS と EOS の 2 トークンを除いた数。超えると、組み立てで行が分かれたり
# (split_long)、1 行 1 系列の学習で答えが切り捨てられたりする。トークナイザがあるとき (check_output に count_tokens を
# 渡したとき) は、本文のトークン数がこれを超えるものを不採用にする
MAX_ROW_TOKENS = 2046
# トークナイザが無いときは、字数で判定する。MAX_ROW_TOKENS に収まる字数の目安である。
# 12/20 の 20 本 (1,846〜3,147 字) は 1 字あたり 0.60〜0.66 トークン (Gemma 4 のトークナイザ) で、最大は 2,003 トークン。
# 0.68 トークンでも 2,046 に収まる 3,000 字を上限とする。12/18 の Claude の 55 本は最大 0.73 トークンだが、1,890 字以下である
MAX_CHARS = 3000
COPY_SHARE = 0.4          # 原文の 20 字の並びが本文に占める割合の上限。12/20 の 20 本は 3.5〜16.4%、12/18 の 55 本は 0.5〜17.8%
REPEAT_MIN = 3            # 同じ文 (20 字以上) がこの回数あれば繰り返しとみなす。12/20・12/18 の 75 本は最多 2 回
ZLIB_MIN = 0.12           # 圧縮率 (zlib) の下限。同じ句の繰り返しで崩れた文は極端に縮む。75 本は 0.23 以上、SPA の 14 万本も 0.14 以上

# 思考の区切りと会話の特殊トークン (<think>・</think>・Gemma の <|channel>…<channel|>・<|im_end|> など)。
# 推論の分離 (reasoning parser) が無い配信では、思考の文章が本文に残る
THINK_RX = re.compile(r"</?think(?:ing)?>|</?reasoning>|\[/?THINK\]|<\|[A-Za-z_][\w\-]*\|?>|<[A-Za-z_][\w\-]*\|>"
                      r"|<(?:start|end)_of_turn>|<(?:bos|eos|pad)>", re.I)
# 英語の文 (区切りが外された配信で残る英語の思考)。8 語以上の並びで、3 字以上の語が 5 語以上あるもの。
# 系列の記号の並び (G, P, M, W …) は語にしない。原文にある並びは除く
EN_RUN = re.compile(r"[A-Za-z][A-Za-z'’]*(?:[ ,;:]+[A-Za-z][A-Za-z'’]*){7,}")
# 日本語の文章に現れる字の範囲 (漢字は foreign_kanji が見る)。ラテン文字・ギリシア文字・記号・かな・全角と半角の形
JA_RANGES = ((0x0000, 0x02FF), (0x0300, 0x036F), (0x0370, 0x03FF), (0x1E00, 0x1FFF), (0x2000, 0x2BFF),
             (0x3000, 0x30FF), (0x31F0, 0x31FF), (0x3200, 0x33FF), (0xFE30, 0xFE4F), (0xFF00, 0xFFEF))
HAN_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))
# 中国語の語法。どの字も cp932 にあるので foreign_kanji では拾えない。日本語の語 (是正・是非・完了・了解・比較的一定 など) は除く。
# 日本語の文章 (架空の規定の原文・ボイラの原文・Claude の生成文、計 6 万本余り) で 0 回であることを確かめた型だけを置く。
# 「是」「了」の直後がひらがなのものは日本語の書き方 (是が非でも・是とする・了した) で、中国語の語法では直後にひらがなは来ない
CHINESE_RX = re.compile(
    r"(?<![国社如々])是(?![非正認々ぁ-ゖ])"                            # 是 (である)
    r"|(?<![完終修満魅校読未議投結責了])了(?![解承知察簡見然ぁ-ゖ])"     # 了 (完了の助詞)
    r"|(?<!比較)的一定"                                          # 割合的一定以下 (12/20 の試作の採用分)
    r"|[个于并它很嘛]"
    r"|以及|其他|其中|之后|以后|然后|之前|或者|根据|可以|没有|而是|以上的(?!確)|以下的(?!確)|因此|而且|但是|如果|一些|由于|此外|只有|只要|情况")
# 文書番号 (AB-101・DS-07・様式の A101-1 など)。英大文字で始まり、ハイフンでつながり、数字を含む
CODE = r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+(?![A-Za-z0-9])"
CODE_RX = re.compile(CODE)
_SEC = r"\d+(?:\.\d+)*"
# 生成文の「<文書番号> の <番号>」。番号の後が参照の形 (「による」「の値」「. 見出し」「項」など) のものだけを読む。
# 「2 つ」「3 か所」「1.5 倍」のような数量と、日付 (2023.03.08) は節番号ではない
REF_RX = re.compile(r"(?P<code>" + CODE + r")(?:\s*[(（][^()（）\n]{1,40}[)）])?(?:\s*[「『][^」』\n]{1,60}[」』])?\s*の\s*"
                    r"(?P<num>\d{1,2}(?:\.\d{1,2})*)(?![\d.]?\d)(?=[ \t]*(?:\.(?!\d)|項(?!目)|節|章|[、。,)）」』\]「『(（・/]|$|に|の|を|で|は|が|と|も|や|へ"
                    r"|から|まで|より|及|又|並|若|およ|また|自身|自体|全体|だけ|のみ|しか|ほか|内|中|以外|そのもの))", re.M)
# 原文の側は広く読む (文書番号の後の題名・括弧書きを読み飛ばし、「5 及び 6」「2 から 5 まで」の並びも読む)
_LIST_SEP = r"、|,|・|及び|又は|および|または|並びに|若しくは|と|や"
_RANGE_SEP = re.compile(r"\s*(から|〜|～|ないし)\s*")
_CHAIN = _SEC + r"(?:\s*(?:" + _LIST_SEP + r"|から|〜|～|ないし)\s*" + _SEC + r")*"
_SRC_REF = re.compile(r"[^\n。]{0,40}?の\s*(" + _CHAIN + ")")
# チャンクの中で自分の文書の節を指す書き方 (「本規定の 6」「この規定の 6」「次の 5.1 から 5.3」「本項の 2.1」など)
_SELF_REF = re.compile(r"(?:(?:本|当該|同)[^\s、。()（）\d]{0,6}?の|この(?:[^\s、。()（）\d]{0,6}?の)?|(?:次|後|前|以下|上記)の)\s*(" + _CHAIN + ")")
# 同じく、番号だけで指す書き方 (「3 に定める」「4 項の表 1」「3. の優先順位」「2 から 5 までの各項」)。
# 表・図・様式の番号と、「の」の後の番号 (「AB-103 の 2 から 5 まで」は AB-103 の節) は除く
_OWN_REF = re.compile(r"(?<![\d.A-Za-z\-表図式第の])(?<![表図式第の] )(" + _CHAIN + r")\s*(?:まで\s*)?"
                      r"(?:\.\s*の|の各?項|項(?!目)|節|章|に定め|による|に示|で定め|を参照|に従)")
# 「<番号> 項」(文書番号の付かない節番号)。「第 2 項」(条の項) と「5 項目」は除く
SEC_KO_RX = re.compile(r"(?<![\d.A-Za-z\-第])(?<!第 )(" + _SEC + r")\s*項(?!目)")
# guards.number_tokens が見ない単位 (2〜10 の整数の後)。表記の揺れは 1 つにそろえる。
# 1 は「1 回動けば足りる」「1 か所に集める」のように数でない言い方が多いので見ない。原文の項目を数えた数になりやすい
# 種・件・段 (「6 種類」「改正の 3 件」「1 段目」) は、Claude の SPA 2.3 万本の言い直しで誤検出が多かったため外した
SMALL_UNITS = (("か所", r"か所|箇所|カ所|ヶ所|ケ所|ヵ所|个所"), ("か月", r"か月|ヶ月|カ月|ケ月|ヵ月|箇月"), ("回", r"回"),
               ("本", r"本"), ("台", r"台"), ("系統", r"系統"), ("枚", r"枚"), ("人", r"人|名"),
               ("分", r"分(?![類野析散布割岐担解離子量配別])"), ("秒", r"秒"), ("週", r"週"), ("°C", r"°C|℃"),
               ("kPa", r"kPa"), ("Pa", r"Pa"), ("GPa", r"GPa"), ("kW", r"kW"), ("MW", r"MW"), ("kV", r"kV"), ("kN", r"kN"),
               ("kg", r"kg"), ("割", r"割(?![合当引増れり])"))
SMALL_RX = re.compile(r"(?<![\d.A-Za-z\-])(\d+)\s*(?:" + "|".join(f"(?P<u{k}>{rx})" for k, (_, rx) in enumerate(SMALL_UNITS)) + ")")
# 指示文の雛形と見出し (SOG_COT_RULES の「(最終の答え)」など)。生成文にそのまま残っていれば、指示文の写しである
TEMPLATE_BITS = tuple(dict.fromkeys(m.group(0) for r in (SOG_COT_RULES, SOG_CC_RULES, SOG_LINK_RULES, SOG_COMMON)
                                    for m in re.finditer(r"\([^()\n]{5,}\)", unicodedata.normalize("NFKC", r))))
TEMPLATE_HEADS = tuple(dict.fromkeys(m.group(1).strip() for r in (SOG_COT_RULES, SOG_CC_RULES, SOG_LINK_RULES, SOG_COMMON)
                                     for m in re.finditer(r"^#+\s*(.+)$", unicodedata.normalize("NFKC", r), re.M)))


def _nf(text: str) -> str:
    """照合用の形 (全角→半角、ハイフンの異体をそろえる)。"""
    return re.sub("[\u2010-\u2015\u2212\u2043\ufe63]", "-", unicodedata.normalize("NFKC", text))


def _num(s: str) -> str:
    return ".".join(str(int(x)) for x in s.split("."))


def think_marks(raw: str) -> list[str]:
    """思考の区切り・会話の特殊トークン。"""
    return list(dict.fromkeys(m.group(0) for m in THINK_RX.finditer(raw)))


def english_runs(text: str, src: str) -> list[str]:
    """原文に無い、英語の 8 語以上の並び。"""
    base = re.sub(r"\s+", " ", _nf(src)).lower()
    out = []
    for m in EN_RUN.finditer(_nf(text)):
        run = re.sub(r"\s+", " ", m.group(0)).strip()
        words = re.findall(r"[A-Za-z]{3,}", run)
        if len(words) >= 5 and any(w.islower() for w in words) and run.lower() not in base:
            out.append(run[:40])
    return out


def foreign_letters(text: str, src: str) -> list[str]:
    """日本語の文章で使わない文字体系の字 (ハングル・キリル文字・注音符号など) のうち、原文に無いもの。"""
    bad = []
    for c in dict.fromkeys(text):
        if c in src or not unicodedata.category(c).startswith("L"):
            continue
        o = ord(c)
        if any(a <= o <= b for a, b in HAN_RANGES) or any(a <= o <= b for a, b in JA_RANGES):
            continue
        bad.append(c)
    return bad


def chinese_usage(text: str, src: str) -> list[str]:
    """中国語の語法の字・語のうち、原文に同じ形で出てこないもの。"""
    seen = {m.group(0) for m in CHINESE_RX.finditer(_nf(src))}
    return list(dict.fromkeys(m.group(0) for m in CHINESE_RX.finditer(_nf(text)) if m.group(0) not in seen))


def codes(text: str) -> set[str]:
    """文書番号らしい字の並び (数字を含むもの)。"""
    return {m.group(0) for m in CODE_RX.finditer(_nf(text)) if any(ch.isdigit() for ch in m.group(0))}


def _chain_nums(chain: str) -> set[str]:
    """「5 及び 6」「2 から 5」「5.1 から 5.3」の番号 (整数の範囲は間の番号も含める)。"""
    out = set()
    for part in re.split(r"\s*(?:" + _LIST_SEP + r")\s*", chain):
        nums = [x for x in _RANGE_SEP.split(part)[::2] if x]
        out |= {_num(x) for x in nums}
        if len(nums) == 2 and "." not in nums[0] + nums[1] and 0 < int(nums[1]) - int(nums[0]) <= 30:
            out |= {str(k) for k in range(int(nums[0]), int(nums[1]) + 1)}
    return out


def section_pairs(C: list[dict], path: dict, base: str) -> tuple[set[tuple[str, str]], set[str]]:
    """原文から読める (文書番号, 節番号) の組と、節番号の一覧。
    原文の「<文書番号> の <番号>」(並びと範囲も読む) と、経路のチャンクの見出し (パンくずと行頭の番号)、
    チャンクが自分の文書の節を指す書き方 (「本規定の 6」「3 に定める」など。その文書の番号の組にする) から作る。"""
    pairs: set[tuple[str, str]] = set()
    t = _nf(base)
    for m in CODE_RX.finditer(t):
        r = _SRC_REF.match(t, m.end())
        if r:
            pairs |= {(m.group(0), n) for n in _chain_nums(r.group(1))}
    for i in path["chunks"]:
        c = C[i]
        own = codes(" ".join([c.get("doc") or "", guards.title_for(c), (c.get("section") or "").split(" > ")[0]]))
        body = _nf(c.get("text", ""))
        nums = {n for rx in (_SELF_REF, _OWN_REF) for r in rx.finditer(body) for n in _chain_nums(r.group(1))}
        for seg in (c.get("section") or "").split(" > "):
            h = re.match(r"\s*(" + _SEC + r")(?:\.|\s|$)", _nf(seg))
            if h:
                nums.add(_num(h.group(1)))
        for line in _nf(c.get("text", "")).splitlines():
            h = re.match(r"\s*(?:#+\s*)?(" + _SEC + r")\.?\s+([^。\n]{1,40})$", line)
            if h:
                nums.add(_num(h.group(1)))
        pairs |= {(d, n) for d in own for n in nums}
    secs = {n for _, n in pairs} | {_num(m.group(1)) for m in SEC_KO_RX.finditer(t)}
    return pairs, secs


def wrong_sections(C: list[dict], path: dict, text: str, base: str) -> list[str]:
    """生成文の「<文書番号> の <番号>」「<番号> 項」のうち、原文と経路の見出しに無いもの。"""
    pairs, secs = section_pairs(C, path, base)
    t = _nf(text)
    bad = [f"{m.group('code')} の {m.group('num')}" for m in REF_RX.finditer(t) if (m.group("code"), _num(m.group("num"))) not in pairs]
    bad += [f"{m.group(1)} 項" for m in SEC_KO_RX.finditer(REF_RX.sub(" ", t)) if _num(m.group(1)) not in secs]
    return list(dict.fromkeys(bad))


def small_numbers(text: str) -> set[str]:
    """2〜10 の整数と単位の組 (「3か所」「2回」など)。guards.number_tokens が見ない単位だけ。"""
    out = set()
    for m in SMALL_RX.finditer(text):
        if 2 <= int(m.group(1)) <= 10:
            unit = next(SMALL_UNITS[k][0] for k in range(len(SMALL_UNITS)) if m.group(f"u{k}") is not None)
            out.add(f"{int(m.group(1))}{unit}")
    return out


def new_small_numbers(text: str, src: str) -> list[str]:
    """原文に無い、2〜10 の整数と単位の組。"""
    out = small_numbers(guards.normalize(_nf(text)))
    return sorted(out - small_numbers(guards.normalize(_nf(src))))


def template_leaks(text: str, src: str) -> list[str]:
    """指示文の雛形 (「(最終の答え)」など) と見出しのうち、本文にそのまま残るもの。原文にもある括弧書き (法令の例など) は除く。"""
    t, s = _nf(text), _nf(src)
    bad = [b for b in TEMPLATE_BITS if b in t and b not in s]
    heads = {re.sub(r"^#+\s*", "", line).strip() for line in t.splitlines() if line.lstrip().startswith("#")}
    return bad + [h for h in TEMPLATE_HEADS if h in heads]


def copy_share(text: str, src: str) -> float:
    """本文の 20 字の並び (5 字おき) のうち、原文にもあるものの割合。"""
    out = guards._shingles(text)
    return len(out & guards._shingles(src, step=1)) / len(out) if out else 0.0


def repetition(text: str) -> list[str]:
    """同じ文の繰り返し・同じ句の繰り返しで崩れた文。"""
    sents = [s.strip() for s in re.split(r"[。！？!?\n]+", text) if len(s.strip()) >= 20]
    top = collections.Counter(sents).most_common(1)
    if top and top[0][1] >= REPEAT_MIN:
        return [f"{top[0][0][:30]} ({top[0][1]} 回)"]
    data = text.encode("utf-8")
    if len(text) >= 400 and len(zlib.compress(data, 9)) / len(data) < ZLIB_MIN:
        return [f"圧縮率 {len(zlib.compress(data, 9)) / len(data):.2f}"]
    return []


def read_jsonl(p: Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- 入力の組み立て (エージェントと run_sog.py で共通)
def doc_label(c: dict) -> str:
    """文書番号と文書名 (見出しの 2 段目)。例: SDB-A501 補機設計の総則"""
    parts = (c.get("section") or "").split(" > ")
    name = parts[1] if len(parts) >= 2 else ""
    num = guards.title_for(c)
    return f"{num} {name}".strip()


def fragments_block(C: list[dict], path: dict) -> str:
    """経路のチャンクを「断片」として並べる。CoT はエンティティのつながりも示す。"""
    lines = []
    labels = path.get("labels") or path.get("entities") or []
    if path["type"] == "cot" and path.get("link") == "ref":
        lines += ["## 経路 (断片をつなぐ参照)",
                  " → ".join(f"{lb} (断片 {k + 1})" for k, lb in enumerate(labels)),
                  "断片 k の本文が、断片 k+1 の文書 (と項) を参照している。参照の先の断片は、参照された文書の中で起点に近い部分であり、参照された項そのものとは限らない。", ""]
    elif path["type"] == "cot":
        lines += ["## 経路 (断片をつなぐエンティティ)",
                  " → ".join(f"{lb} (断片 {k + 1})" for k, lb in enumerate(labels)),
                  "断片 k と断片 k+1 は、上のエンティティの共起でつながっている。つながりの強さは断片ごとに違う。", ""]
    else:
        lines += ["## 着目するエンティティ", "、".join(f"{lb} (断片 {k + 1})" for k, lb in enumerate(labels)), ""]
    for k, i in enumerate(path["chunks"]):
        c = C[i]
        lines += [f"## 断片 {k + 1} (文書: {doc_label(c)} / 見出し: {c.get('section', '')})"]
        ctx = guards.context_block(C, i).strip()
        if ctx:
            lines += ["(この断片は節の途中から始まる。次は直前の内容で、意味を取るためだけに使う)",
                      "\n".join(l for l in ctx.splitlines() if l.startswith("- "))]
        lines += [c["text"].strip(), ""]
    return "\n".join(lines)


def rules_for(typ: str) -> str:
    return SOG_COT_RULES if typ == "cot" else SOG_CC_RULES


def build_prompt(C: list[dict], path: dict) -> str:
    """1 本分の完全な指示文 (run_sog.py が OpenAI 互換の窓口に送る形)。"""
    return "\n\n".join([rules_for(path["type"]), SOG_LINK_RULES, SOG_COMMON.strip(),
                        "# 入力", fragments_block(C, path)])


def source_text(C: list[dict], path: dict) -> str:
    """数値の照合に使う原文 (断片の本文と、渡した直前の文脈)。"""
    out = []
    for i in path["chunks"]:
        out.append(C[i]["text"])
        out.append(guards.context_block(C, i))
    return "\n".join(out)


def check_output(C: list[dict], path: dict, raw: str, count_tokens=None) -> tuple[str | None, str | None, list]:
    """(採用テキスト, 不採用の理由, 原文に無い数など)。理由の名前は学習コンソールの表示名 (views/sog.py の REASONS) と対になる。
    count_tokens (文字列 → トークン数。トークナイザがあるときに渡す) を渡すと、長さは採用テキストのトークン数で判定する
    (MAX_ROW_TOKENS を超えると「長すぎる」)。渡さないときは字数で判定する (MAX_CHARS を超えると「長すぎる」)。"""
    marks = think_marks(raw)
    if marks:
        return None, "思考の区切りが残る", marks
    text, note = R.clean_output(guards.fix_kana_numerals(raw))
    if text is None:
        return None, note, []
    docs = [guards.title_for(C[i]) for i in path["chunks"]]
    src = source_text(C, path)
    ok, why, extra = guards.verify(text, src, " ".join(docs))
    if not ok:
        return None, why, extra
    miss = [d for d in dict.fromkeys(docs) if d and d not in text]
    if miss:
        return None, "断片の文書に触れていない", miss
    if path["type"] == "cot" and not (re.search(r"^問[:：]", text, re.M) and re.search(r"^答え?[:：]", text, re.M)):
        return None, "問いと答えが無い", []
    meta = [w for w in META_WORDS if w in text]
    if meta:
        return None, "メタの語", meta
    odd = foreign_kanji(text, src)
    if odd:
        return None, "日本語に無い字", odd
    # ここから SoG だけの検査。文書番号と節番号は、経路の見出し (labels) と文書名も原文として扱う
    base = "\n".join([src, " ".join(path.get("labels") or path.get("entities") or []), *docs, *(doc_label(C[i]) for i in path["chunks"])])
    for reason, found in (("日本語に無い文字体系", lambda: foreign_letters(text, src)),
                          ("中国語の語法", lambda: chinese_usage(text, src)),
                          ("英文の混入", lambda: english_runs(text, src)),
                          ("原文に無い数値", lambda: new_small_numbers(text, src)),
                          ("原文に無い文書番号", lambda: sorted(codes(text) - codes(base))),
                          ("原文に無い節番号", lambda: wrong_sections(C, path, text, base)),
                          ("指示文の混入", lambda: template_leaks(text, src)),
                          ("同じ文の繰り返し", lambda: repetition(text))):
        bad = found()
        if bad:
            return None, reason, bad
    share = copy_share(text, src)
    if share >= COPY_SHARE:
        return None, "原文の丸写し", [f"{share:.0%}"]
    if count_tokens is not None:
        n = count_tokens(text)
        if n > MAX_ROW_TOKENS:
            return None, "長すぎる", [f"{n:,} トークン"]
    elif len(text) > MAX_CHARS:
        return None, "長すぎる", [f"{len(text):,} 字"]
    return text, note, extra


# ---------------------------------------------------------------- 仕事の作成
def job_header(name: str, types: set[str]) -> str:
    lines = [f"# SoG の生成の仕事 {name}", "",
             "## あなたの役割", R.SYS, "",
             "## やること",
             "この後に並ぶ「経路」のそれぞれについて、指定された型の文章を 1 本書く。経路は、架空の社内規定の別々の文書から取った 2〜3 個の断片 (チャンク) と、それらをつなぐエンティティである。",
             "出力は継続事前学習の学習データに使う。文書をまたいで知識を結び付けて学ばせることが目的であり、断片に無い事実・数値・定め・つながりを 1 つでも混ぜるとモデルが誤った知識を覚える。",
             "1 本ごとに、その経路の指示だけを受けたつもりで独立に書くこと。後の経路ほど手を抜くことの無いよう、最後まで同じ質で書くこと。",
             "", "## 書き出しの形",
             "経路を 1 つ書き終えるごとに、各経路の見出しにある「書き出し先」のファイルに Write ツールで書く (1 経路 1 ファイル)。中身は次の形にする。",
             "```", f"{SEP} <鍵>", "<本文>", "```",
             f"鍵は見出しのとおり (例: 「{SEP} h1-000123|cot」)。本文には見出しの行・前置き・断り書き・型の名前を書かない。本文の中に「{SEP}」を書かない。",
             "全部書き終えたら、書き出し先のファイルが全経路分あることを確かめ、書いたファイルの数だけを 1 行で返すこと。ほかのファイルは読まない・変えない。", ""]
    for t in ("cot", "cc"):
        if t in types:
            lines += [f"## 型 {t}: {TYPE_JA[t]} の決まり (論文の指示文)", rules_for(t), ""]
    lines += [SOG_LINK_RULES, "", SOG_COMMON.strip(), ""]
    return "\n".join(lines)


def path_block(C: list[dict], path: dict, key: str, out_file: str) -> str:
    return "\n".join(["", "---", "", f"# 経路 {path['pid']} (型 {path['type']}: {TYPE_JA[path['type']]}、{len(path['chunks'])} 断片)",
                      f"- 書き出し先: {out_file}", f"- 鍵: {key}", "", fragments_block(C, path)])


def group_of(p: dict) -> str:
    """試作の取り分けの単位: cc / cot_h1・cot_h2 (共起の経路) / ref_h1・ref_h2 (参照の経路)。"""
    if p["type"] == "cc":
        return "cc"
    return f"{'ref' if p.get('link') == 'ref' else 'cot'}_h{p.get('hop', 1)}"


def parse_take(spec: str) -> dict[str, int]:
    out = {}
    for part in filter(None, (x.strip() for x in spec.split(","))):
        k, _, v = part.partition("=")
        out[k.strip()] = int(v)
    return out


def load_selected(graph: Path, names: str, subsets: str) -> list[dict]:
    lo, hi = (0, 10 ** 9)
    if subsets:
        a, _, b = subsets.partition("-")
        lo, hi = int(a), int(b or a)
    out = []
    for n in filter(None, names.split(",")):
        out += [p for p in read_jsonl(graph / n) if lo <= p.get("subset", 0) <= hi]
    return out


def cmd_make(a):
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    run = Path(a.run)
    (run / "jobs").mkdir(parents=True, exist_ok=True)
    paths = load_selected(Path(a.graph), a.selected, a.subsets)
    if a.take:                                   # 型・ホップごとの本数を無作為に取る (試作用)
        rnd = random.Random(a.seed)
        want = parse_take(a.take)
        pool: dict[str, list] = {}
        for p in paths:
            pool.setdefault(group_of(p), []).append(p)
        picked = []
        for g, n in want.items():
            ps = pool.get(g, [])
            picked += rnd.sample(ps, min(n, len(ps)))
            if len(ps) < n:
                print(f"  {g}: 候補 {len(ps)} 本しかない (指定 {n})")
        paths = picked
    done = {r["key"] for r in read_jsonl(run / "sog_agent.jsonl")}
    todo = [p for p in paths if f"{p['pid']}|{p['type']}" not in done]
    start = len(list((run / "jobs").glob("job_*.md")))
    n_job = 0
    for j in range(0, len(todo), a.per_job):
        name = f"job_{start + n_job + 1:04d}"
        part = todo[j:j + a.per_job]
        body = [job_header(name, {p["type"] for p in part})]
        for p in part:
            key = f"{p['pid']}|{p['type']}"
            out_file = str((run / "out" / name / f"{p['pid']}.txt").resolve())
            body.append(path_block(C, p, key, out_file))
        (run / "jobs" / f"{name}.md").write_text("\n".join(body) + "\n", encoding="utf-8")
        (run / "out" / name).mkdir(parents=True, exist_ok=True)
        n_job += 1
    # 回収で使う経路の情報を残す
    with open(run / "paths.jsonl", "a", encoding="utf-8") as fh:
        for p in todo:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    kinds = {}
    for p in todo:
        kinds[group_of(p)] = kinds.get(group_of(p), 0) + 1
    print(f"仕事 {n_job} 個 (1 つに {a.per_job} 本、計 {len(todo)} 本 {kinds}) → {run / 'jobs'}")


# ---------------------------------------------------------------- 回収
def parse_out(p: Path) -> dict[str, str]:
    txt = p.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(rf"^{SEP}\s*([\w\-]+\|(?:cot|cc))\s*\n(.*?)(?=^{SEP}\s*[\w\-]+\|(?:cot|cc)\s*$|\Z)", txt, re.S | re.M):
        out[m.group(1)] = m.group(2).strip()
    return out


def cmd_collect(a):
    C = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    run = Path(a.run)
    P = {f"{p['pid']}|{p['type']}": p for p in read_jsonl(run / "paths.jsonl")}
    acc_p, rej_p = run / "sog_agent.jsonl", run / "sog_agent.jsonl.rejected"
    done = {r["key"] for r in read_jsonl(acc_p)}
    seen_rej = {(r["key"], r.get("file")) for r in read_jsonl(rej_p)}
    want = {}
    for jf in sorted((run / "jobs").glob("job_*.md")):
        for m in re.finditer(r"^- 鍵: (.+)$", jf.read_text(encoding="utf-8"), re.M):
            want[m.group(1).strip()] = jf.stem
    cnt = {"採用": 0, "不採用": 0, "字数": 0}
    reasons: dict[str, int] = {}
    with open(acc_p, "a", encoding="utf-8") as fa, open(rej_p, "a", encoding="utf-8") as fr:
        for f in sorted((run / "out").glob("job_*/*.txt")):
            for k, raw in parse_out(f).items():
                if k in done or k not in want or k not in P or (k, str(f)) in seen_rej:
                    continue
                p = P[k]
                text, note, extra = check_output(C, p, raw)
                if text is None:
                    fr.write(json.dumps({"key": k, "reason": note, "extra": extra, "text": raw, "file": str(f)}, ensure_ascii=False) + "\n")
                    cnt["不採用"] += 1; reasons[note] = reasons.get(note, 0) + 1
                    continue
                docs = [C[i].get("doc", "") for i in p["chunks"]]
                # sections は経路のチャンクの節 (sog_pipeline.py・run_sog.py の出力と同じ列。組を (文書, 節) で照らせる)
                rec = {"text": text, "kind": f"sog_{p['type']}", "key": k, "pid": p["pid"], "type": p["type"],
                       "hop": p.get("hop", 1), "subset": p.get("subset"), "src_idxs": p["chunks"],
                       "sections": [C[i].get("section") for i in p["chunks"]], "docs": docs,
                       "doc": docs[0], "src_key": f"sog:{p['pid']}", "entities": p.get("labels") or p.get("entities"),
                       "title": " / ".join(dict.fromkeys(doc_label(C[i]) for i in p["chunks"])),
                       "corpus": Path(a.src).name, "model": a.model, "made_by": "claude-code-agent", "job": want[k]}
                fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done.add(k); cnt["採用"] += 1; cnt["字数"] += len(text)
    missing = sorted(k for k in want if k not in done)
    json.dump(missing, open(run / "missing.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(json.dumps({"今回": cnt, "不採用の理由": reasons, "採用の累計": len(read_jsonl(acc_p)), "鍵の数": len(want),
                      "まだ無い鍵": len(missing)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--run", required=True); m.add_argument("--src", required=True)
    m.add_argument("--graph", required=True, help="sog_graph.py の作業の置き場")
    m.add_argument("--selected", default="selected_h1.jsonl", help="選んだ経路のファイル名 (カンマ区切り)")
    m.add_argument("--subsets", default="", help="使う束の範囲 (例 0-1)")
    m.add_argument("--take", default="", help="型・ホップごとの本数を無作為に取る (例 cot_h1=24,cot_h2=16,cc=16)")
    m.add_argument("--per-job", type=int, default=10); m.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True); c.add_argument("--src", required=True)
    c.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    {"make": cmd_make, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
