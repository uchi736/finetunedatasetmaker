#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「事実の台帳」の説明ページを作る (2026-11-22)。台帳と本文の実物から例を取り出す。

  python3 scripts/dummy/make_ledger_html.py <出力のディレクトリ> [本文のディレクトリの名前]

<出力>/jijitsu-daicho.html (公開用。html・head・body の枠なし) と <出力>/ledger.html (手元で開く用。枠つき) を書く。
"""
import collections
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_check import has_value, parse, ref_pattern  # noqa: E402
from ledger import ROOT, Ledger, norm  # noqa: E402

OUT = Path(sys.argv[1]); DOCS = sys.argv[2] if len(sys.argv) > 2 else "docs_haiku55_v2"
R = ROOT / "data/dummy_main"
L = Ledger(R)
E = html.escape
texts = {p.stem: p.read_text(encoding="utf-8") for p in (R / DOCS).glob("*.md")}
parsed = {d: parse(t) for d, t in texts.items()}
rep = json.load(open(R / f"report_{DOCS.replace('docs_', '')}.json", encoding="utf-8"))


def sentence(fid: str) -> str:
    """その事実を書いている本文の 1 文 (行) を返す"""
    f = L.facts[fid]; lines = parsed[f["doc"]]["sections"][f["sec"]]
    t = f["type"]
    for ln in lines:
        n = norm(ln)
        if t in ("value", "override") and all(has_value(c, n) for c in (f.get("cells") or [f["value"]])) and (f.get("table") or all(norm(m) in n for m in f.get("must", []))):
            hit = ln
        elif t == "restate" and has_value(L.resolve(fid)["value"], n) and all(norm(m) in n for m in f.get("must", [])):
            hit = ln
        elif t == "ref" and ref_pattern(*f["to"].split("#")).search(n):
            hit = ln
        elif t == "defer" and norm(f["external"]) in n and norm(f["subject"])[:6] in n:
            hit = ln
        else:
            continue
        if t in ("ref", "defer"):                       # 参照や委ねは、その文だけを切り出す
            key = norm(f["to"].split("#")[0]) if t == "ref" else norm(f["external"])
            sub = norm(f["subject"])[:5]
            cands = [s for s in re.split(r"(?<=。)", hit) if key in norm(s)]
            return next((s for s in cands if sub in norm(s)), cands[0] if cands else hit).strip()
        if t == "override":
            return hit.strip()
        if f.get("table"):
            return "表の行: " + " / ".join(c.strip() for c in hit.strip().strip("|").split("|"))
        v = norm((f.get("cells") or [f.get("value") or L.resolve(fid)["value"]])[0])
        return next((s for s in re.split(r"(?<=。)", hit) if v in norm(s)), hit).strip()
    raise SystemExit(f"本文に見つからない: {fid}")


def mark(text: str, *vals: str) -> str:
    out = E(text)
    for v in vals:
        out = out.replace(E(v), f"<b class='v'>{E(v)}</b>")
    return out


def where(fid):
    f = L.facts[fid]
    return f"{f['doc']} の {f['sec']}"


f1 = L.facts["P102-05"]
kinds = collections.Counter("table" if f.get("table") else f["type"] for f in L.facts.values())
per_doc = collections.Counter(f["doc"] for f in L.facts.values())
chars = rep["chars"]; avg = round(sum(chars.values()) / len(chars)); per_fact = round(sum(chars.values()) / len(L.facts))
need_lo, need_hi = round(1150000 / per_fact, -2), round(1400000 / per_fact, -2)

ROWS = [
    ("値", kinds["value"], "この項に値そのものを書く", "G001-09", f"{L.facts['G001-09']['subject']}: {L.facts['G001-09']['value']}", ["1.3 mm"]),
    ("表の行", kinds["table"], "表の 1 行を 1 件として持つ", "M201-T1-2", "火炉の水管 | STB340 | 432 ℃", ["432 ℃"]),
    ("参照", kinds["ref"], "値はほかの文書にある。文書番号と項で指し、値は書かない", "P102-04", "胴及び管寄せの腐れ代 → SDB-G001 の 5.2", ["SDB-G001 の 5.2"]),
    ("上書き", kinds["override"], "共通の規定の値を、1 つの系列に限って別の値に代える", "S701-02", "AQ 系列の腐れ代: 1.7 mm (SDB-G001 の 5.2 の 1.3 mm に代える)", ["1.7 mm", "SDB-G001 の 5.2"]),
    ("再掲", kinds["restate"], "ほかの文書の値を、同じ値でもう一度書く", "S701-10", "耐圧部の設計寿命: 26 年 (SDB-G001 の 5.1 と同じ値)", ["26 年"]),
    ("委ね", kinds["defer"], "手元に無い文書で決まる。名前を挙げ、値は書かない", "V401-09", "安全弁の製造者の選定 → 機種別設計指示書", ["機種別設計指示書"]),
]
kind_rows = "".join(
    f"<tr><td class='k'>{E(k)}</td><td class='n'>{n}</td><td>{E(desc)}</td><td>{E(led)}<span class='at'>{E(where(fid))}</span></td><td class='q'>{mark(sentence(fid), *vals)}</td></tr>"
    for k, n, desc, fid, led, vals in ROWS)

eff = "".join(f"<tr><td class='k'>{E(L.facts[of]['subject'])}</td><td>{E(L.facts[of]['doc'])} の {E(L.facts[of]['sec'])}</td>"
              f"<td class='n'>{E(v['共通'])}</td><td class='n'><b class='v'>{E(v['AQ'])}</b></td></tr>"
              for of, v in ((o, L.effective(o)) for o in ("G001-09", "P102-05", "K601-03")))

BEFORE = [
    ("誰が行うか", "材料の選定そのものはボ材が担当し、その結果に基づいて許容引張応力を JIS B 8201 から引き、胴及び管寄せの計算に用いる。",
     "P102-12", "胴及び管寄せの厚さを算定する部門: ボ耐圧"),
    ("上限を超えたときの扱い", "上限を超える穴は、補強の要否を個別に検討する対象となる。", "P102-17", "径が上限を超える穴の扱い: 補強する"),
    ("上限か下限か (Gemma 4 の例)", "安全弁の合計の吹出し容量は、最大蒸発量に対して 108 % とし、これはボイラー構造規格の定めより厳しく定めている。",
     "V401-02", "合計の吹出し容量: 108 % 以上"),
]
before_rows = "".join(f"<tr><td class='k'>{E(k)}</td><td class='q bad'>{E(old)}</td><td>{E(led)}</td><td class='q'>{mark(sentence(fid), *re.findall(r': (.+)$', led))}</td></tr>"
                      for k, old, fid, led in BEFORE)


def hbar(label, n, mx, col, note=""):
    return (f"<div class='br'><span class='lab'>{E(label)}</span><span class='tr'><span class='trk'><span class='b' style='width:{max(n / mx * 100, 0.6):.1f}%;background:{col}'></span></span>"
            f"<span class='vv'>{note or f'{n:,} 件'}</span></span></div>")


chain = [("S701-08", "SDB-S701 の 4"), ("P102-01", "SDB-P102 の 2"), ("P101-02", "SDB-P101 の 3.1")]
chain_html = "<span class='ar'>→</span>".join(
    f"<div class='card{' end' if i == 2 else ''}'><span class='tag'>{E(w)}</span><span class='q'>{mark(sentence(fid), 'SDB-P102 の 2', 'SDB-P101 の 3.1', '6.5 %')}</span>"
    f"<span class='st'>{'値がある。ここで終わる' if i == 2 else '値は無い。先をたどる'}</span></div>" for i, (fid, w) in enumerate(chain))

CSS = """
:root { color-scheme: light; --bg: #ffffff; --ink: #1c2430; --sub: #5b6573; --line: #cfd6df; --soft: #f4f7fa; --acc: #17756b; --acc-soft: #eef7f5; --warn: #8a5a0c; --warn-soft: #fff8ea; --bad: #a23b2a; }
/* 配置: 1 段組みの文書。図は実物のカードを横に並べ、幅が狭いときは縦に積む */
html { background: var(--bg); }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: "Hiragino Sans", "Yu Gothic UI", "Noto Sans JP", Meiryo, sans-serif; font-size: 15px; line-height: 1.8; }
.page { max-width: 980px; margin: 0 auto; padding-block: 28px 64px; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size: 26px; margin: 0 0 2px; letter-spacing: .02em; }
.meta { color: var(--sub); font-size: 13px; margin: 0 0 18px; }
h2 { font-size: 19px; margin: 44px 0 10px; padding-bottom: 6px; border-bottom: 2px solid var(--acc); text-wrap: balance; }
h3 { font-size: 15px; margin: 22px 0 6px; }
p { margin: 8px 0; max-width: 46em; }
ul { margin: 6px 0; padding-left: 22px; max-width: 46em; }
.dec { border: 2px solid #c77d12; background: var(--warn-soft); border-radius: 8px; padding: 12px 18px; margin: 14px 0; }
.dec b.h { color: var(--warn); }
.cap { color: var(--sub); font-size: 12.5px; margin: 4px 0 0; }
b.v { background: #fff1b8; color: var(--ink); padding: 0 3px; border-radius: 3px; font-weight: 700; }
.flow { display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 12px 0 4px; }
.flow .ar { align-self: center; color: var(--acc); font-size: 22px; font-weight: 700; }
.card { flex: 1 1 220px; min-width: 0; border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px; background: var(--bg); display: flex; flex-direction: column; gap: 6px; font-size: 14px; }
.card.src { background: var(--acc-soft); border-color: #b9dcd7; }
.card.end { border: 2px solid var(--acc); }
.card .tag { font-size: 12px; font-weight: 700; color: var(--acc); letter-spacing: .04em; }
.card .st { font-size: 12.5px; color: var(--sub); border-top: 1px dashed var(--line); padding-top: 4px; margin-top: auto; }
.card dl { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; }
.card dt { color: var(--sub); white-space: nowrap; } .card dd { margin: 0; }
.card ul { padding-left: 18px; margin: 0; }
.q { font-family: "Hiragino Mincho ProN", "Yu Mincho", serif; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; margin: 10px 0; }
th, td { border: 1px solid var(--line); padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: #eef2f7; font-weight: 600; white-space: nowrap; }
td.k { font-weight: 600; background: var(--soft); white-space: nowrap; }
td.n { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
td.q { min-width: 15em; } td.bad { color: var(--bad); }
.at { display: block; color: var(--sub); font-size: 12px; }
.br { display: grid; grid-template-columns: 210px 1fr; align-items: center; gap: 10px; margin: 7px 0; font-size: 13.5px; max-width: 760px; }
.br .lab { text-align: right; } .br .tr { display: flex; align-items: center; min-width: 0; }
.br .trk { flex: 1 1 auto; min-width: 0; display: block; }
.br .b { display: block; height: 20px; border-radius: 0 4px 4px 0; }
.br .vv { flex: 0 0 9.5em; margin-left: 8px; white-space: nowrap; font-variant-numeric: tabular-nums; }
.two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 10px 0; }
.two .card { font-size: 13.5px; }
@media (max-width: 700px) { .two { grid-template-columns: 1fr; } .br { grid-template-columns: 1fr; gap: 2px; } .br .lab { text-align: left; } .flow .ar { transform: rotate(90deg); flex-basis: 100%; text-align: center; } }
"""

body = f"""<div class="page">
<h1>事実の台帳</h1>
<p class="meta">2026 年 11 月 22 日。主のコーパスにするダミーの社内規定を作るための、もとになる一覧の説明である。例はすべて、試作 10 本の台帳と本文の実物から取った。</p>

<div class="dec"><b class="h">決めること</b>　台帳の事実 約 {need_lo:,.0f}〜{need_hi:,.0f} 件を、どの方法で作るか。
案は、文書の体系(約 300 本の一覧と参照の骨組み)を対話で作り、文書ごとの台帳は API の Claude Opus 5.5 に書かせて、点検に通ったものだけを採る方法である。費用の見積りは 40〜80 ドルである。費用を掛けない場合は、対話の中で数十本ずつ作る。日数が掛かる。</div>

<h2>1　台帳とは</h2>
<p>台帳は、文書に書く事実を、文章にする前に 1 件ずつ並べた一覧である。1 件は、どの文書のどの項に、何について、どんな値を書くかを表す。本文は、この一覧をもとに生成モデルが文章にする。</p>
<div class="flow">
  <div class="card src"><span class="tag">台帳の 1 件</span>
    <dl><dt>文書と項</dt><dd>{E(f1['doc'])} の {E(f1['sec'])}</dd><dt>何について</dt><dd>{E(f1['subject'])}</dd><dt>値</dt><dd><b class="v">{E(f1['value'])}</b></dd><dt>補足</dt><dd>{E(f1['law'])}より厳しい社内値</dd></dl>
    <span class="st">作り手: Claude Code の対話</span></div>
  <span class="ar">→</span>
  <div class="card"><span class="tag">本文の 1 文</span><span class="q">{mark(sentence('P102-05'), f1['value'])}</span>
    <span class="st">書き手: Claude Haiku 5.5</span></div>
  <span class="ar">→</span>
  <div class="card"><span class="tag">点検</span>
    <ul><li>値が一字も変わっていない</li><li>決めた項に書いてある</li><li>法令の名前が、値と同じ文にある</li></ul>
    <span class="st">スクリプトで照合する。モデルは使わない</span></div>
</div>
<p class="cap">図 1　台帳の 1 件が、本文の 1 文になり、点検されるまで。黄色は台帳の値である。</p>

<h2>2　台帳を先に作る理由</h2>
<ul>
  <li>生成モデルに事実を作らせないためである。台帳なしで規定を書かせると、数値も決まりもモデルが作り、文書どうしで食い違う。</li>
  <li>学習後の評価の正解になる。学習したモデルに「{E(f1['subject'])}は」と聞いたとき、正解が「{E(f1['value'])}」であると台帳から言える。</li>
  <li>文書をまたぐ関係を仕込める。参照や上書きは、台帳で先に決めておかないと整合が取れない。</li>
</ul>

<h2>3　事実の種類</h2>
<p>試作 10 本の台帳は {len(L.facts)} 件で、種類は次の 6 つである。</p>
<div class="wrap"><table>
<tr><th>種類</th><th>件数</th><th>意味</th><th>台帳の中身</th><th>本文</th></tr>
{kind_rows}
</table></div>

<h2>4　文書をまたぐ関係</h2>
<h3>参照を 2 回たどる例</h3>
<div class="flow">{chain_html}</div>
<p class="cap">図 2　AQ 系列の規定から始めて、2 回たどると値に着く。値は最後の文書にだけ書いてある。</p>
<p>台帳の点検は、参照を先まで順にたどり、必ず値のある事実で終わることを確かめる。途中で循環するもの、値を書かない事項で終わるものは、本文を作る前に不合格にする。</p>
<h3>上書きの例</h3>
<div class="wrap"><table>
<tr><th>事項</th><th>共通の規定での場所</th><th>共通の値</th><th>AQ 系列の値</th></tr>
{eff}
</table></div>
<p>上書きは系列別の規定からだけ行える。台帳の点検は、上書きを当てはめたあとの値が、系列ごとに 1 つに決まることを確かめる。</p>

<h2>5　台帳に書いていないと起きること</h2>
<p>事実 107 件の台帳で作った本文には、台帳に無い決まりが入った。下の表の上 2 行は Claude Haiku 5.5、3 行目は Gemma 4 が書いた文である。台帳に書いていない部分を、生成モデルが自分で埋めたためである。その部分を台帳に書くと、本文は台帳どおりになった。</p>
<div class="wrap"><table>
<tr><th>台帳に無かったこと</th><th>生成モデルが作った文</th><th>台帳に足した事実</th><th>今の本文</th></tr>
{before_rows}
</table></div>
<p>3 本を読んで数えた「台帳に無い決まり」の件数は、次のとおりである。</p>
{hbar('事実 107 件の台帳', 10, 10, '#c9ced6')}
{hbar('事実 211 件の台帳', 0, 10, '#17756b')}
<p class="cap">図 3　台帳に無い決まりの件数。書き手はどちらも Claude Haiku 5.5、読んだのは同じ 3 本である。</p>
<p>残る問題は理由の文である。「〜ためである」の部分は生成モデルの作文で、技術的に不正確な説明が 3 本で 2 件あった。</p>

<h2>6　点検で確かめること</h2>
<div class="two">
  <div class="card"><span class="tag">台帳の点検(本文を作る前)</span><ul>
    <li>参照の先の文書・項・事実が実在する</li><li>参照を先までたどると、値で終わる</li><li>参照が循環しない</li>
    <li>上書きのあとの値が、系列ごとに 1 つに決まる</li><li>改正の前後の値が、今の値とつながる</li><li>同じ事項の値が、2 つの文書に無い</li></ul></div>
  <div class="card"><span class="tag">本文の点検(本文を作った後)</span><ul>
    <li>台帳の値が、決めた項に、一字も変わらずにある</li><li>参照の文があり、先の値を写していない</li>
    <li>台帳に無い数値・文書番号が無い</li><li>台帳に無い決まりの文・部門の割り当てが無い</li><li>参照の先の本文に、その項が実際にある</li></ul></div>
</div>
<p>不合格の文書は、理由を添えて書き直させる。書き直した文書を参照している文書も、点検し直す。これを不合格が無くなるまで、上限 4 回まで繰り返す。試作 10 本は、4 回目までに全部が合格した。</p>

<h2>7　必要な量</h2>
<p>試作の本文は 1 本平均 {avg:,} 字で、事実 1 件あたり約 {per_fact} 字になった。社内規定 約 2,000 ページに相当する 115〜140 万字を作るには、事実が約 {need_lo:,.0f}〜{need_hi:,.0f} 件要る。</p>
{hbar('今ある台帳(試作 10 本)', len(L.facts), need_hi, '#17756b')}
{hbar('必要な台帳', need_hi, need_hi, '#c9ced6', f'約 {need_lo:,.0f}〜{need_hi:,.0f} 件')}
<p class="cap">図 4　台帳の事実の件数。本文を書く費用は全体で 4〜5 ドルの見積りで、手間が掛かるのは台帳の側である。</p>
</div>
"""
head = "<title>事実の台帳</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n<style>" + CSS + "</style>\n"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "jijitsu-daicho.html").write_text(head + body, encoding="utf-8")
(OUT / "ledger.html").write_text('<!DOCTYPE html>\n<html lang="ja">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                                 + head + "</head>\n<body>\n" + body + "</body>\n</html>\n", encoding="utf-8")
tags = re.findall(r"<(/?)(div|table|tr|td|th|ul|li|span|p|h[1-4]|b|dl|dt|dd)\b[^>]*>", body)
depth = collections.Counter()
for close, nm in tags:
    depth[nm] += -1 if close else 1
print("開閉の差:", {k: v for k, v in depth.items() if v} or "なし", "/", len(head + body) // 1024, "KB / 事実", len(L.facts), "/ 1 件あたり", per_fact, "字 / 必要", need_lo, need_hi)
for w in ("DGX", "Spark", "192.168", "gx10"):
    assert w not in body, w
