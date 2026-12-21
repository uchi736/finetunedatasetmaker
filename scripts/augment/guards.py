# -*- coding: utf-8 -*-
"""拡張データの品質を守る共通部品 (2026-11-12 の見直しで追加)。

run_spa.py と build_datasets.py から使う。LLM は呼ばない。

  title_for(chunk)        文書名 (法令の正式名称 / 技報の記事名)
  is_table_chunk(text)    数字と記号が多い表のチャンクかどうか
  heldout_indices(chunks) 学習側で評価用に取り置いたチャンクの番号
  verify(out, src, ...)   合成文の数値・条番号が原文にあるかの機械照合
  split_focus(text, ...)  2 本目以降の合成文で重点を置く部分

見直しで分かった問題 (これらを防ぐための部品):
  - プロンプトに文書名が無く、条番号がどの規格のものか分からない合成文ができていた
  - 評価用に取り置いた 42 チャンクも書き換えの対象になっていた
  - 表のチャンクから無意味な文や、原文に無い数値を含む文ができていた
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

# 法令 20 文書の正式名称 (corpus_clean.jsonl の doc → 名称)。原文の冒頭で確認済み。
REGULATION_TITLES = {
    "01_anewho": "労働安全衛生法",
    "02_boiler_anzen": "ボイラー及び圧力容器安全規則",
    "03_boiler_kouzou": "ボイラー構造規格",
    "04_atsuyoki_kouzou": "圧力容器構造規格",
    "05_kogata_boiler_kouzou": "小型ボイラー及び小型圧力容器構造規格",
    "08_kagi_shorei": "発電用火力設備に関する技術基準を定める省令",
    "09_kagi_kaishaku_240315": "発電用火力設備の技術基準の解釈",
    "11_ippan_kisoku": "一般高圧ガス保安規則",
    "11_kouatsu_gas_ho": "高圧ガス保安法",
    "14_youki_hoan": "容器保安規則",
    "15_taiki_ho": "大気汚染防止法",
    "15_taiki_kisoku": "大気汚染防止法施行規則",
    "33_denji_kisoku": "電気事業法施行規則",
    "34_yousetu_kaisyaku": "電気事業法施行規則に基づく溶接事業者検査(火力設備)の解釈",
    "41_anewho_seirei": "労働安全衛生法施行令",
    "42_anewho_kisoku": "労働安全衛生規則",
    "43_kouatsu_seirei": "高圧ガス保安法施行令",
    "44_taiki_seirei": "大気汚染防止法施行令",
    "45_tokutei_setsubi": "特定設備検査規則",
    "46_kikai_kentei": "機械等検定規則",
    # 2026-11-13 に足した文書 (corpus_v2_add_*.jsonl。build_corpus_add.sh)。名称は原文の冒頭で確認済み。
    "06_kani_boiler_kouzou": "簡易ボイラー等構造規格",
    "07_tsutatsu_0430004": "ボイラー構造規格及び圧力容器構造規格の全部改正について",
    "12_kagi_saimoku_kokuji": "発電用火力設備に関する技術基準の細目を定める告示",
    "13a_ippan_kinousei_kijun": "一般高圧ガス保安規則の機能性基準の運用について",
    "13b_tokutei_setsubi_kinousei_kijun": "特定設備検査規則の機能性基準の運用について",
    "13b_tokutei_setsubi_betten1": "特定設備検査規則関係例示基準 別添1 特定設備の技術基準の解釈",
    "13b_tokutei_setsubi_betten2": "特定設備検査規則関係例示基準 別添2 平底円筒形貯槽の技術基準の解釈",
    "13b_tokutei_setsubi_betten3": "特定設備検査規則関係例示基準 別添3 バルク貯槽の技術基準の解釈",
    "13b_tokutei_setsubi_betten4": "特定設備検査規則関係例示基準 別添4 特定設備の部品等の技術基準の解釈",
    "13b_tokutei_setsubi_betten5": "特定設備検査規則関係例示基準 別添5 特定設備製造設備及び特定設備検査設備の技術基準の解釈",
    "13b_tokutei_setsubi_betten6": "特定設備検査規則関係例示基準 別添6 品質管理の方法及び検査のための組織の技術基準の解釈",
    "13b_tokutei_setsubi_betten7": "特定設備検査規則関係例示基準 別添7 第二種特定設備の技術基準の解釈",
    "13d_kouatsu_unyou_kaishaku": "高圧ガス保安法及び関係政省令の運用及び解釈について(内規)",
    "35_heiyou_boiler": "自家用汽力発電所において発電用と工場用とに併用するボイラーの取扱いについて",
}

# 学習側 (llm-trainer) が評価損失用に取り置いているチャンク。環境変数 CPT_HELDOUT で差し替え可。
# 既定はリポジトリの隣にある llm-trainer の取り置き
DEFAULT_HELDOUT = str(Path(__file__).resolve().parents[3] / "llm-trainer" / "data" / "CPT" / "boiler_eval.jsonl")


def title_for(chunk: dict) -> str:
    """文書名。法令は正式名称、技報は記事名 (doc の「v47n1_02_」を除いた部分)。"""
    if chunk.get("title"):
        return chunk["title"]
    doc = chunk.get("doc") or ""
    if doc in REGULATION_TITLES:
        return REGULATION_TITLES[doc]
    # 自社技報「v47n1_02_」、三菱重工技報「mhi_v63n4_634040_」、日立評論「hitachi_2013_05_02_」の接頭辞を外す
    return re.sub(r"^(?:mhi_)?v\d+n\d+_\d+_|^hitachi_\d{4}_(?:ex_)?\d{2}_[0-9a-z]+_", "", doc) or doc


def is_regulation(chunk: dict) -> bool:
    return (chunk.get("doc") or "") in REGULATION_TITLES


def is_table_chunk(text: str, threshold: float = 0.25) -> bool:
    """数字と表の記号が全体の threshold を超えるチャンクは表とみなす (材料表・許容応力表など)。"""
    if not text:
        return False
    n = sum(c.isdigit() or c in "-.|≧≦~‐－" for c in text)
    return n / len(text) > threshold


def skip_reason(chunk: dict) -> str | None:
    """書き換えの対象から外す理由。対象にするなら None。

    表 (数字の羅列)、附則 (施行期日と経過措置)、参考文献は、書き換えても知識として意味が薄く、
    誤った文の元になる。原文としては学習データに残す (外すのは書き換えだけ)。
    """
    if is_table_chunk(chunk.get("text", "")):
        return "表"
    last = (chunk.get("section") or "").split(" > ")[-1]
    section = chunk.get("section") or ""
    if "附則" in section:
        return "附則"
    if re.match(r"^(?:\d+\.?\s*)?(?:参考文献|REFERENCES?|文献)$", last.strip(), re.I):
        return "参考文献"
    return None


def _shingles(text: str, n: int = 20, step: int = 5) -> set[str]:
    t = re.sub(r"\s+|#", "", unicodedata.normalize("NFKC", text))
    return {t[i:i + n] for i in range(0, max(len(t) - n, 0) + 1, step)}


def heldout_indices(chunks: list[dict], path: str | None = None, threshold: float = 0.5) -> set[int]:
    """取り置きファイルの本文と重なるチャンクの番号。ファイルが無ければ空。

    分割を変えても同じ本文を取り置けるよう、先頭の一致ではなく 20 字の並びの重なりで判定する
    (チャンクの 20 字の並びの threshold 以上が取り置きの本文に含まれれば取り置き)。
    """
    p = Path(path or os.getenv("CPT_HELDOUT", DEFAULT_HELDOUT))
    if not p.exists():
        return set()
    held: set[str] = set()
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            held |= _shingles(json.loads(line).get("text", ""), step=1)
    out = set()
    for i, c in enumerate(chunks):
        body = c.get("text", "")
        if body.startswith("[") and "\n" in body:        # パンくずの行は数えない
            body = body.split("\n", 1)[1]
        sh = _shingles(body)
        if sh and len(sh & held) / len(sh) >= threshold:
            out.add(i)
    return out


# ---------------------------------------------------------------- 数値と条番号の照合
_KD = "〇一二三四五六七八九"
_UNIT = {"十": 10, "百": 100, "千": 1000}
# 数ではない語 (変換すると誤検出になる)
_NOT_NUMBER = ("千葉", "百分率", "数千", "数百", "数十", "何千", "何百", "何十", "十分")
# 小さい数 (10 以下) は列挙の番号と区別できないので、単位が付くときだけ照合する
_MEASURE = r"(個|倍|メガパスカル|MPa|ミリメートル|mm|センチメートル|cm|メートル|パーセント|%|度|時間|年|月|日)"


def _kanji_to_int(s: str) -> str:
    if all(c in _KD for c in s):                      # 二九一 のような位取り表記
        return str(int("".join(str(_KD.index(c)) for c in s)))
    total = cur = 0
    for c in s:
        if c in _KD:
            cur = _KD.index(c)
        else:
            total += (cur or 1) * _UNIT[c]
            cur = 0
    return str(total + cur)


def normalize(text: str) -> str:
    """全角→半角、漢数字→算用数字 (一・三 → 1.3、五十 → 50)。"""
    t = unicodedata.normalize("NFKC", text)
    for w in _NOT_NUMBER:
        t = t.replace(w, "")
    t = re.sub(r"([〇一二三四五六七八九])・([〇一二三四五六七八九]+)", r"\1.\2", t)
    t = re.sub(r"[〇一二三四五六七八九十百千]+", lambda m: _kanji_to_int(m.group(0)), t)
    return t.replace(",", "")


def _trim(x: str) -> str:
    return x.rstrip("0").rstrip(".") if "." in x else x


# 日付の書き方の違い (2013.05.14 / 2013/5/14 / 2013年5月14日) を同じ形にそろえる (2026-12-12)。
# 以前は「2013.05.14」を小数の 2013.05 と読み、書き換えの「2013年5月14日」を原文に無い数値として捨てていた
# (Qwen3.6 の 1 巡目で不採用の 38%、改正来歴のチャンクは採用 21%)。
_DATE_YMD = re.compile(r"(?<![\d.])((?:19|20)\d{2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{1,2})(?![\d.])")
_DATE_YM = re.compile(r"(?<![\d.])((?:19|20)\d{2})\s*[./\-]\s*(0?[1-9]|1[0-2])(?![\d.])")


def _dates(t: str) -> str:
    t = _DATE_YMD.sub(lambda m: f"{m.group(1)}年{int(m.group(2))}月{int(m.group(3))}日", t)
    return _DATE_YM.sub(lambda m: f"{m.group(1)}年{int(m.group(2))}月", t)


def number_tokens(text: str) -> set[str]:
    """照合に使う数の集合。10 を超える数と小数はそのまま、10 以下の整数は「2個」のように単位付きで持つ。"""
    t = _dates(normalize(text))
    out = set()
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        x = m.group(0)
        try:
            v = float(x)
        except ValueError:
            continue
        if "." in x or v > 10:
            out.add(_trim(x))
    for m in re.finditer(r"(?<![\d.])(\d+)\s*" + _MEASURE, t):   # 「10.0mm」の 0mm、「09月」の 0 付きを拾わない
        if float(m.group(1)) <= 10:
            out.add(str(int(m.group(1))) + m.group(2))
    return out


def article_tokens(text: str) -> set[str]:
    """第N条 (枝番つきも) の集合。"""
    return set(re.findall(r"第\d+条(?:の\d+)*", normalize(text)))


_KANA_NI = re.compile(r"第[〇一二三四五六七八九十百千ニ]*ニ[〇一二三四五六七八九十百千ニ]*(?=[条項号章節編款])")


def fix_kana_numerals(text: str) -> str:
    """「第ニ条」(片仮名のニ) を「第二条」に直す。生成モデルがよく書き誤る (2 チャンクの試しで 42 本中 11 本)。"""
    return _KANA_NI.sub(lambda m: m.group(0).replace("ニ", "二"), text)


def verify(output: str, source: str, title: str = "", allow_new_numbers: bool = False):
    """合成文を原文と照合する。戻り値は (採否, 理由, 原文に無い数の一覧)。

    - 条番号: 原文に無い条番号が合成文にあれば不採用 (どの型でも)
    - 数値  : 原文に無い数があれば不採用。allow_new_numbers=True (設例を置く問答) のときは記録だけ
    """
    base = source + "\n" + title
    if re.search(r"第[ァ-ヶ]+[条項号]", output):          # 「第ニ条」(片仮名のニ) のような表記くずれ
        return False, "条番号の表記くずれ", []
    extra_art = article_tokens(output) - article_tokens(base)
    if extra_art:
        return False, "原文に無い条番号", sorted(extra_art)
    extra_num = sorted(number_tokens(output) - number_tokens(base))
    if extra_num and not allow_new_numbers:
        return False, "原文に無い数値", extra_num
    return True, None, extra_num


# ---------------------------------------------------------------- 2 本目以降の重点
def split_focus(text: str, regulation: bool, max_parts: int = 6) -> list[str]:
    """チャンクを重点の単位に分ける。法令は条ごと (1 つの条だけなら項ごと)、それ以外は段落または文のまとまり。"""
    if text.startswith("[") and "\n" in text:        # パンくずの行は重点にしない
        text = text.split("\n", 1)[1]
    if regulation:
        parts = re.split(r"(?=(?:^|\n|。)\s*(?:\([^)\n]{1,20}\)\s*)?第[〇一二三四五六七八九十百千0-9]+条(?:の[〇一二三四五六七八九十0-9]+)*[ 　（(\n])", text)
        parts = [p.strip("。\n 　") for p in parts if len(p.strip()) >= 40]
        if len(parts) < 2:                          # 1 つの条だけのチャンクは項 (２、３…) で分ける
            parts = [p.strip() for p in re.split(r"(?m)^(?=[2-9２-９][ 　])", text) if len(p.strip()) >= 40]
    else:
        parts = [p.strip() for p in re.split(r"\n{1,}", text) if len(p.strip()) >= 40]
        if len(parts) < 2:
            sents = re.findall(r"[^。]+。", text)
            n = max(1, len(sents) // 3)
            parts = ["".join(sents[i:i + n]) for i in range(0, len(sents), n)]
            parts = [p for p in parts if len(p) >= 40]
    parts = [p for p in parts if "。" in p or "．" in p]   # 見出しだけのまとまりは重点にしない
    if len(parts) > max_parts:                      # 多すぎるときは隣どうしをまとめる
        k = -(-len(parts) // max_parts)
        parts = ["\n".join(parts[i:i + k]) for i in range(0, len(parts), k)]
    return parts if len(parts) >= 2 else []


def focus_for(text: str, regulation: bool, sample: int) -> str:
    """sample 0 は文章全体 (重点なし)。1 以降は重点の単位を順に回す。"""
    if sample <= 0:
        return ""
    parts = split_focus(text, regulation)
    if not parts:
        return ""
    return parts[(sample - 1) % len(parts)][:600]


# ---------------------------------------------------------------- 直前の文脈
# チャンクが条や表の途中から始まると、主文 (「次の表の…に使用してはならない」等) が前のチャンクに残り、
# 書き換えで意味が反転する (2026-11-12 に確認。ボイラー構造規格第二条の表で「使用してはならない」が
# 「使用できる」「用いなければならない」になっていた)。前のチャンクから主文と直前の部分を取り出して渡す。
_ART_HEAD = re.compile(
    # 条の書き出し (見出し + 第N条 + 最初の 1 文)。行頭か句点・括弧の直後にあるものだけを取り、
    # 文中の参照 (「法第八条第一号の…」「第六条の規定により」) は取らない。e-Gov 由来の本文は条番号の後に空白が無い。
    r"(?:^|(?<=[\n。)）\s]))(?:[(（][^)）\n]{1,30}[)）]\s*)?"
    r"第[〇一二三四五六七八九十百千]+条(?:の[〇一二三四五六七八九十]+)*[ 　]?"
    r"(?![第のにをはがでと、。及又並か(（「])[^。]{5,400}。", re.M)


def context_for(chunks: list[dict], i: int, tail_chars: int = 400, lookback: int = 2) -> tuple[str, str]:
    """(このチャンクの前で最後に始まった条の書き出し, 直前のチャンクの末尾)。同じ文書の中だけを見る。無ければ空文字。

    条の書き出しは直前 2 チャンクまでしか遡らない (遠くまで遡ると別の条を誤って結び付ける)。"""
    doc = chunks[i].get("doc")
    if i == 0 or chunks[i - 1].get("doc") != doc:
        return "", ""
    tail = chunks[i - 1]["text"].strip()[-tail_chars:]
    head = ""
    if is_regulation(chunks[i]) and not _ART_HEAD.match(chunks[i]["text"].strip()):
        for j in range(i - 1, max(-1, i - 1 - lookback), -1):
            if chunks[j].get("doc") != doc:
                break
            ms = list(_ART_HEAD.finditer(chunks[j]["text"]))
            if ms:
                head = ms[-1].group(0).strip()[:400]
                break
    return head, tail


def context_block(chunks: list[dict], i: int) -> str:
    """プロンプトに入れる「直前の文脈」の節。無ければ空文字。"""
    if "part" in chunks[i]:
        # 見出しで分けたコーパス (corpus_v2)。節の先頭のチャンクには文脈は要らない。
        # 続きのチャンクには、その節 (条) の最初の 1 文と、直前のチャンクの末尾を渡す
        if not chunks[i].get("part"):
            return ""
        head = chunks[i].get("head", "")
        # 節名だけでは、別文書（評価用の文書を含む）の本文を拾うことがある。
        current = chunks[i]
        same_section = (i > 0 and current.get("doc") and current.get("section")
                        and chunks[i - 1].get("doc") == current["doc"]
                        and chunks[i - 1].get("section") == current["section"])
        tail = chunks[i - 1]["text"].strip()[-300:] if same_section else ""
    else:
        head, tail = context_for(chunks, i)
    if not head and not tail:
        return ""
    head_label = ("この文章が属する条・節の最初の文" if "part" in chunks[i]
                  else "この文章の前で最後に始まった条の書き出し (この文章はその続きである可能性が高い)")
    lines = ["\n## 直前の文脈",
             "次は、この文章の前に書かれている内容である。書き換えの対象ではないが、文章の意味を正しく取るために必ず踏まえること。",
             "文章が表や列挙の途中から始まっているときは、ここにある主文 (何を定める表・列挙か、禁止か義務か) に従って意味を取ること。",
             "主文が分からないときは、禁止・義務・許可を決めつけず、対応関係の列挙として書くこと。",
             "直前の文脈にしか書かれていない事項 (この文章に出てこない材料・数値・対象) は本文に書かないこと。"]
    if head:
        lines.append(f"- {head_label}: {head}")
    if tail:
        lines.append(f"- 直前の部分: …{tail}")
    return "\n".join(lines) + "\n"

