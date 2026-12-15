# -*- coding: utf-8 -*-
"""書き出した学習データ (train.jsonl) の一部を、そのままの形で見せるページを作る。
使い方: python3 scripts/make_corpus_sample_html.py data/output/mix_check_20261122 ~/docs/cpt-pipeline-guide/corpus-sample.html"""
import base64, collections, html, json, re, sys
from pathlib import Path

D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); DUMMY = Path("data/dummy_main_v3")
tr = [json.loads(l) for l in open(D / "train.jsonl", encoding="utf-8")]
man = json.load(open(D / "manifest.json", encoding="utf-8"))
COL = {"main": "#2a78d6", "adjacent": "#1baf7a", "replay": "#9aa3af"}
JA = {"main": "主", "adjacent": "隣接", "replay": "リプレイ"}
WHAT = {"main": "ダミーの社内規定 341 本", "adjacent": "法令・通達と自社技報", "replay": "一般の日本語 Web 文章の試し取り"}


def odd_ratio(t: str) -> float:
    n = o = 0
    for ch in t:
        if ch.isspace(): continue
        n += 1; c = ord(ch)
        ok = (c < 0x250 or 0x370 <= c < 0x400 or 0x2000 <= c < 0x2BFF or 0x2E80 <= c < 0x2FDF or 0x3000 <= c < 0x30FF
              or 0x3200 <= c < 0x33FF or 0x3400 <= c < 0x4DBF or 0x4E00 <= c < 0x9FFF or 0xF900 <= c < 0xFAFF or 0xFF00 <= c < 0xFFEF)
        o += not ok
    return o / max(n, 1)


def is_crumb(lines, i):
    return bool(re.fullmatch(r"\[[^\]\n]{2,300}\]", lines[i])) and (i == 0 or not lines[i - 1].strip())


def show(rec, limit=None):
    """学習データの 1 系列を、モデルに渡る文字のまま出す。チャンクの頭の行 (文書名 > 見出し) だけ色を付ける"""
    lines = rec["text"].split("\n"); o = []; n = 0
    for i, ln in enumerate(lines):
        n += len(ln) + 1
        if limit and n > limit:
            keep = len(ln) + 1 - (n - limit)  # 1 行が長いときは行の途中で切る
            if keep > 40: o.append(html.escape(ln[:keep]) + "…")
            o.append('<span class="cut">(以下略)</span>'); break
        o.append(f'<span class="crumb">{html.escape(ln)}</span>' if is_crumb(lines, i) else html.escape(ln))
    return "\n".join(o)


def card(rec, title, note, limit=None):
    return (f'<div class="smp"><div class="smph"><span class="tag" style="background:{COL[rec["layer"]]}">{JA[rec["layer"]]}</span>'
            f'<b>{title}</b><span class="num">{rec["n_tokens"]:,} トークン・{len(rec["text"]):,} 字・チャンク {rec["n_pieces"]} 個</span></div>'
            f'<p class="cap">{note}</p><pre class="txt">{show(rec, limit)}</pre></div>')


by = collections.defaultdict(list)
for r in tr: by[r["layer"]].append(r)
pick = lambda layer, f: next(r for r in by[layer] if f(r))
m_fig = pick("main", lambda r: "\n図 1 " in r["text"] and r["text"].find("\n図 1 ") < 1500)
m_tbl = pick("main", lambda r: r["text"].count("|---") >= 2 and "\n図 1 " not in r["text"] and r["n_tokens"] > 1700)
a_law = pick("adjacent", lambda r: re.match(r"\[[^\]\n]*法 > 第[^\]\n]*\]\n第", r["text"]) and r["n_pieces"] >= 4 and r["n_tokens"] > 1500)
a_own = pick("adjacent", lambda r: "緒言" in r["text"][:200] and odd_ratio(r["text"]) < 0.001 and r["n_tokens"] > 1700)
a_title = pick("adjacent", lambda r: r["text"].startswith("[コンクリート構造物における気泡消失理論") or "\n\n[コンクリート構造物における気泡消失理論" in r["text"][:10])
a_head = pick("adjacent", lambda r: r["text"].startswith("[電気事業法施行規則 > 別表第二"))
rp = pick("replay", lambda r: r["n_tokens"] > 1600)

# 隣接の文字化け (詰める前のチャンクで数える)
adj = [json.loads(l) for l in open(D / "by_layer/adjacent.jsonl", encoding="utf-8")]
bad_head = [r for r in adj if odd_ratio(r["text"].split("\n", 1)[0]) >= 0.10]
bad_body = [r for r in adj if odd_ratio(r["text"].split("\n", 1)[-1]) >= 0.03]
bad_docs = len({r["doc"] for r in bad_head} | {r["doc"] for r in bad_body})
adj_tok = sum(int(r["n"]) for r in adj)

def n_docs(r):
    ls = r["text"].split("\n")
    return len({ls[i][1:-1].split(" > ")[0] for i in range(len(ls)) if is_crumb(ls, i)})
mix = {k: sum(n_docs(r) >= 2 for r in by[k]) for k in ("main", "adjacent")}
heads = collections.Counter(r["text"].split("\n", 1)[0] for r in adj)
head_tok = collections.Counter()
for r in adj: head_tok[r["text"].split("\n", 1)[0]] += int(r["n"])
big = [h for h, n in heads.items() if n >= 6]
big_n = sum(heads[h] for h in big); big_tok = sum(head_tok[h] for h in big)
spa_path = DUMMY / "aug/spa_qwen36.jsonl"
spa = [json.loads(l) for l in open(spa_path, encoding="utf-8")] if spa_path.exists() else []
spa_ex = {}
for r in spa:
    if r["src_idx"] == spa[0]["src_idx"]:
        spa_ex.setdefault(r["kind"], r)
src_chunks = [json.loads(l) for l in open(DUMMY / "corpus_md_fig.jsonl", encoding="utf-8")]
SPA_JA = {"spa_key_concepts": "要点の整理", "spa_mind_map": "階層の整理", "spa_implications": "言えることの列挙", "spa_qa_ct": "理由や仮定を問う問答",
          "spa_case_study": "設例", "spa_discussion": "対話", "spa_teacher_style": "解説"}

L = man["layers"]; TOT = man["tokens"]
stack = '<div class="stk">' + "".join(
    f'<span style="flex:{L[k]["tokens"]};background:{COL[k]}" title="{JA[k]}: {L[k]["tokens"]:,} トークン"></span>' for k in ("main", "adjacent", "replay")) + "</div>"
rows = "".join(
    f'<tr><td class="k"><span class="sw" style="background:{COL[k]}"></span>{JA[k]}</td><td>{WHAT[k]}</td><td class="n">{L[k]["sequences"]:,} 本</td>'
    f'<td class="n">{L[k]["tokens"]/1e4:,.0f} 万</td><td class="n">{100*L[k]["tokens"]/TOT:.1f}%</td>'
    f'<td class="n">{man["selection"][k]["budget"]/1e4:,.0f} 万</td><td class="n">{100*L[k]["tokens"]/man["selection"][k]["budget"]:.1f}%</td></tr>'
    for k in ("main", "adjacent", "replay"))

fig = "A502-F1"
png = base64.b64encode((DUMMY / "figs" / f"{fig}.png").read_bytes()).decode()
fig_read = next(json.loads(l) for l in open(DUMMY / "figs_text_qwen36_v3.jsonl", encoding="utf-8") if json.loads(l)["fig"] == fig)["text"]
md = (DUMMY / "docs/SDB-A502.md").read_text(encoding="utf-8")
fig_sent = next(p for p in md.split("\n\n") if "図 1 に示す" in p)

page = f'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>学習データの実物: 確認用に書き出した系列の一部</title>
<style>
  :root {{ color-scheme: light; --ink: #1c2430; --sub: #5b6573; --line: #cfd6df; }}
  html {{ background: #fff; }}
  body {{ margin: 0; background: #fff; color: var(--ink); font-family: "Noto Sans JP", "Hiragino Sans", "Yu Gothic UI", Meiryo, sans-serif; line-height: 1.75; font-size: 15px; }}
  .page {{ max-width: 1100px; margin: 0 auto; padding: 32px 24px 64px; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }}
  .meta {{ color: var(--sub); font-size: 13px; margin-bottom: 20px; }}
  h2 {{ font-size: 19px; margin: 46px 0 10px; padding-bottom: 6px; border-bottom: 2px solid #17756b; }}
  h2 .no {{ display: inline-block; background: #17756b; color: #fff; border-radius: 4px; padding: 0 9px; margin-right: 8px; font-size: 15px; }}
  p {{ margin: 8px 0; }}
  .cap {{ color: var(--sub); font-size: 13px; margin: 4px 0 6px; }}
  code {{ font-family: Consolas, monospace; font-size: 12.5px; background: #f1f4f8; padding: 1px 5px; border-radius: 4px; }}
  .lead {{ border: 1px solid #b9dcd7; border-left: 5px solid #17756b; border-radius: 6px; padding: 12px 18px; background: #f4faf9; }}
  .lead ul {{ margin: 4px 0 0; padding-left: 20px; }}
  .find {{ border-left: 4px solid #c77d12; background: #fffaf0; padding: 8px 14px; border-radius: 0 6px 6px 0; margin: 10px 0; font-size: 14px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; margin: 10px 0; }}
  th, td {{ border: 1px solid var(--line); padding: 6px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #eef2f7; font-weight: 600; white-space: nowrap; }}
  td.k {{ font-weight: 600; background: #f7f9fc; white-space: nowrap; }}
  td.n {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .wrap {{ overflow-x: auto; }}
  .stk {{ display: flex; gap: 2px; height: 26px; border-radius: 4px; overflow: hidden; margin: 6px 0 2px; }}
  .stk span {{ min-width: 3px; }}
  .sw {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: -1px; margin-right: 6px; }}
  .smp {{ border: 1px solid var(--line); border-radius: 8px; margin: 16px 0; overflow: hidden; }}
  .smph {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 8px 14px; background: #f7f9fc; border-bottom: 1px solid var(--line); font-size: 14px; }}
  .smph .tag {{ color: #fff; border-radius: 4px; padding: 0 9px; font-size: 12.5px; }}
  .smph .num {{ margin-left: auto; color: var(--sub); font-size: 12.5px; font-variant-numeric: tabular-nums; }}
  .smp .cap {{ padding: 6px 14px 0; }}
  pre.txt {{ margin: 6px 0 0; padding: 12px 14px; max-height: 400px; overflow: auto; white-space: pre-wrap; word-break: break-all; font-family: "Noto Sans Mono CJK JP", Consolas, monospace; font-size: 12.5px; line-height: 1.6; border-top: 1px dashed var(--line); background: #fff; }}
  .crumb {{ background: #fff1cc; border-radius: 3px; padding: 0 4px; font-weight: 600; }}
  .cut {{ color: var(--sub); }}
  .two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
  .two img {{ width: 100%; border: 1px solid var(--line); border-radius: 6px; }}
  .box {{ border: 1px solid var(--line); border-radius: 6px; padding: 8px 12px; margin: 0 0 10px; font-size: 13.5px; }}
  .box b.h {{ display: block; font-size: 12.5px; color: var(--sub); }}
  .box pre {{ margin: 4px 0 0; white-space: pre-wrap; font-family: inherit; font-size: 13px; }}
  @media (max-width: 800px) {{ .two {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="page">
<h1>学習データの実物: 確認用に書き出した系列の一部</h1>
<div class="meta">2026-11-22　対象: 学習コーパス作成プログラムの確認用の書き出し(<code>{html.escape(man["name"])}</code>)</div>

<div class="lead">
<b>この頁の位置づけ</b>
<ul>
<li>学習コーパス作成プログラムが書き出した <code>train.jsonl</code> から、層ごとに系列を抜き出し、モデルに渡る文字のまま示す。</li>
<li>書き出しは全 {man["sequences"]:,} 系列・{TOT/1e4:,.0f} 万トークンである。入っているのは原文だけである。拡張した文章は作成中であり、作成済みの {len(spa):,} 本の例を 6 章に示す。</li>
<li>実物の確認で見つかった 4 点を直した。直す前と直した後を下の表に示す。</li>
</ul>
</div>
<div class="wrap"><table>
<tr><th>直した点</th><th>層</th><th>直し方</th><th>直す前</th><th>直した後</th><th>実例</th></tr>
<tr><td class="k">図の中身が入っていない</td><td>主</td><td>図を画像の読めるモデルに読ませて文章にし、本文で図に触れる段落のすぐ後に差し込む</td><td>図 132 枚の値が 0 個</td><td>132 枚を差し込み。図の値 668 個のうち 664 個が文章にある</td><td>3 章</td></tr>
<tr><td class="k">1 系列に別々の文書のチャンクが並ぶ</td><td>主・隣接</td><td>原文は文書の順のまま詰める</td><td>主 453 系列すべてで順が混ざる</td><td>1 つの文書のチャンクは元の順で続く</td><td>3 章</td></tr>
<tr><td class="k">題名や式が文字化けしている</td><td>隣接</td><td>文書の最初の見出しから題名を付け直す。化けた式の行を除く</td><td>題名 158 チャンク、式 15 チャンク</td><td>題名 {len(bad_head)} チャンク、式 {len(bad_body)} チャンク</td><td>4 章</td></tr>
<tr><td class="k">法令の見出しと中身が合わない</td><td>隣接</td><td>チャンクの頭にある別表・様式・条の番号で見出しを付け直す。数字の羅列と様式名の一覧は除く</td><td>同じ見出しに 6 個以上続くチャンクが 623 個</td><td>{big_n:,} 個。見出しを付け直したチャンクは 572 個、除いたチャンクは 128 個</td><td>4 章</td></tr>
</table></div>
<p class="cap">評価用に、ダミーの社内規定 341 本のうち 17 本を取り置いた。取り置いた文書の原文と、そこから作る拡張は学習データに入れない。</p>

<h2><span class="no">1</span>全体の構成</h2>
<p>1 系列は、同じ層のチャンクを 2,048 トークンまで詰めたものである。原文は文書の順のまま詰める。目標は 2 億トークンであり、今の量は目標の {100*TOT/man["total_target"]:.1f}% にあたる。</p>
{stack}
<div class="wrap"><table>
<tr><th>層</th><th>中身</th><th>系列</th><th>トークン</th><th>今の割合</th><th>2 億での目標</th><th>目標に対する今の量</th></tr>
{rows}
</table></div>
<p class="cap">トークン数は Gemma 4 12B のトークナイザで数えた実数である。リプレイは本番で使う候補の代わりに、一般の日本語 Web 文章を 20 万トークンだけ取って入れている。</p>

<h2><span class="no">2</span>1 系列の形</h2>
<div class="wrap"><table>
<tr><th>項目</th><th>中身</th><th>例</th></tr>
<tr><td class="k">text</td><td>学習に使う文章。チャンクを空行でつないだもの</td><td>3 章以降の実例を参照</td></tr>
<tr><td class="k">layer</td><td>層の名前</td><td><code>{m_tbl["layer"]}</code></td></tr>
<tr><td class="k">n_tokens</td><td>系列のトークン数</td><td class="n">{m_tbl["n_tokens"]:,}</td></tr>
<tr><td class="k">n_pieces</td><td>詰めたチャンクの数</td><td class="n">{m_tbl["n_pieces"]}</td></tr>
<tr><td class="k">kinds</td><td>原文か拡張かの別</td><td><code>{html.escape(json.dumps(m_tbl["kinds"]))}</code></td></tr>
</table></div>
<p>各チャンクの頭には「文書名 &gt; 見出し」の行が付く。以下の実例では、この行を <span class="crumb">[文書名 &gt; 見出し]</span> のように色を付けて示す。色は表示のためのものであり、学習データには文字だけが入る。</p>

<h2><span class="no">3</span>主の実例</h2>
<p>主は、知識を入れる対象の文書である。ダミーの社内規定 341 本から取り置きの 17 本を除いた 324 本、{man["selection"]["main"]["records_original"]:,} チャンクが入っている。</p>
{card(m_fig, "図の文章を含む系列", "「図 1」で始まる段落が、図を読み取って差し込んだ文章である。1 つの文書のチャンクが元の順で続く。")}
<div class="two">
<div>
<div class="box"><b class="h">差し込んだ文章の例 (SDB-A502 の図 1)</b><pre>{html.escape(fig_read)}</pre></div>
<p class="cap">図 132 枚を読ませて図の元データと突き合わせると、値は 668 個のうち 664 個が文章に現れた。落ちた 4 個のうち 3 個はグラフの軸の 0 であり、値の読み誤りは 1 個である。機器のつながりの正しさは、機械では確かめていない。この例では「吸込口」を「吸入口」と読み誤っている。</p>
</div>
<div><img alt="SDB-A502 図 1 押込通風機の系統と各部の値" src="data:image/png;base64,{png}"></div>
</div>
{card(m_tbl, "表を含む系列", "表は Markdown の表の記法のまま入る。")}
<div class="find"><b>チャンクの並び</b>　主の {len(by["main"]):,} 系列のうち {mix["main"]:,} 系列には 2 つの文書のチャンクが入る。文書の終わりと次の文書の始まりが 1 つの系列に入るためであり、それぞれの文書の中の順は保たれる。</div>

<h2><span class="no">4</span>隣接の実例</h2>
<p>隣接は、分野の言葉づかいに慣らすための文書である。公開の法令・通達と自社技報の {len(adj):,} チャンクが入っている。他社の技報は入れていない。</p>
{card(a_law, "法令の系列", "条ごとに 1 チャンクになっている。")}
{card(a_head, "見出しを付け直した系列", "直す前の見出しは「附則 > 第一条（施行期日）」であった。チャンクの頭にある別表の番号で付け直した。冒頭だけを示す。", limit=700)}
{card(a_own, "自社技報の系列", "PDF から取り出した本文である。式や図の説明文が本文に混ざる。")}
{card(a_title, "題名を付け直した系列", "直す前は題名の行が読めない文字であった。文書の最初の見出しに残っていた題名で付け直した。冒頭だけを示す。", limit=600)}
<div class="find"><b>直した後に残るもの</b>　同じ見出しに 6 個以上のチャンクが続く箇所は {len(big)} あり、計 {big_n:,} チャンク・{big_tok/1e4:,.0f} 万トークンである。多くは長い別表である。見出しを付け直した 572 チャンクのうち無作為に 24 個を見て、誤りは 1 個であり、その原因は直した。全数は確かめていない。</div>

<h2><span class="no">5</span>リプレイの実例</h2>
<p>リプレイは、元のモデルが持つ一般の知識と言葉づかいを保つための文章である。分野とは関係のない Web の文章が入る。</p>
{card(rp, "一般の Web 文章の系列", "見出しの行は付かない。長い文章は行の切れ目で分けて詰めている。")}

<h2><span class="no">6</span>拡張した文章の例と、まだ入っていないもの</h2>
<p>主の拡張は、1 つのチャンクを 7 種類の形に書き換えて作る。生成には Qwen3.6 を使い、原文に無い数値を含む文章は機械で照合して捨てている。下は、1 つのチャンクとその書き換えである。学習データにはまだ入れていない。</p>
<div class="smp"><div class="smph"><span class="tag" style="background:{COL["main"]}">主</span><b>元のチャンク</b><span class="num">{len(src_chunks[spa[0]["src_idx"]]["text"]) if spa else 0:,} 字</span></div><pre class="txt">{html.escape(src_chunks[spa[0]["src_idx"]]["text"]) if spa else ""}</pre></div>
{"".join(f'<div class="smp"><div class="smph"><span class="tag" style="background:#7a5cc4">拡張</span><b>{SPA_JA.get(k, k)}</b><span class="num">{len(r["text"]):,} 字</span></div><pre class="txt">{html.escape(r["text"])}</pre></div>' for k, r in spa_ex.items())}
<div class="wrap"><table>
<tr><th>まだ入っていないもの</th><th>今の状態</th><th>要る量</th></tr>
<tr><td class="k">主の拡張した文章</td><td>作成中。作成済み {len(spa):,} 本</td><td>1 チャンクあたり約 {man["selection"]["main"]["need_augmented_per_chunk"]:.0f} 本</td></tr>
<tr><td class="k">隣接の拡張した文章</td><td>0 本</td><td>1 チャンクあたり約 {man["selection"]["adjacent"]["need_augmented_per_chunk"]:.0f} 本</td></tr>
<tr><td class="k">リプレイの本番分</td><td>試し取り 20 万トークンのみ</td><td>2,000 万トークン</td></tr>
</table></div>
</div>
</body>
</html>
'''
OUT.write_text(page, encoding="utf-8")
print("書いた:", OUT, f"{len(page)/1024:.0f} KB", "div 開", page.count("<div"), "閉", page.count("</div>"),
      "| 題名化け", len(bad_head), "本文化け", len(bad_body), "文書", bad_docs)
