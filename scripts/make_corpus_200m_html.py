# -*- coding: utf-8 -*-
"""2 億トークンのコーパスの組み立ての整理ページを作る (2026-11-21 改訂: 主=社内データ、この研究環境のコーパス=隣接)。"""
W=760
def seg(parts,total,h=28):
    o='<div class="stk" style="height:%dpx">'%h
    for name,n,col,ink in parts:
        o+=f'<span style="flex:{n};background:{col};color:{ink}" title="{name}: {n:,} 万トークン">{name if n/total>0.07 else ""}</span>'
    return o+'</div>'
def bar(label,n,mx,col,note=''):
    return f'<div class="br"><span class="lab">{label}</span><span class="tr"><span class="b" style="width:{max(n/mx*420,2):.0f}px;background:{col}" title="{n:,} 万トークン"></span><span class="v">{n:,} 万トークン{note}</span></span></div>'
PUB,OWN,TP='#1baf7a','#2a78d6','#c9ced6'
cand=''.join([
 bar('自社技報(988 本、今ある)',338,2500,OWN),
 bar('法令・通達(今ある)',101,2500,PUB),
 bar('電力・原子力の法令・告示・白書',373,2500,PUB,'　取り込みは判断待ち'),
 bar('他社の技報(今ある分)',127,2500,TP,'　使わない'),
 bar('他社の技報 6 社(未取得)',2430,2500,TP,'　使わない'),
])
def scen(main):
    rep=2000; adj=812; rest=20000-rep-adj
    return f'<tr><td class="n">{main:,} 万</td><td class="n">{rest:,} 万</td><td class="n">約 {rest/main:,.0f} 倍</td>'
html=f'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>整理: 2 億トークンのコーパスの組み立てと、足りないもの</title>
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
  .cap {{ color: var(--sub); font-size: 12.5px; }}
  code {{ font-family: Consolas, monospace; font-size: 12.5px; background: #f1f4f8; padding: 1px 5px; border-radius: 4px; }}
  .dec {{ border: 2px solid #c77d12; border-radius: 8px; padding: 12px 18px; background: #fffaf0; margin: 14px 0; }}
  .dec b.h {{ color: #8a5a0c; }}
  .lead {{ border: 1px solid #b9dcd7; border-left: 5px solid #17756b; border-radius: 6px; padding: 12px 18px; background: #f4faf9; }}
  .lead ul {{ margin: 4px 0 0; padding-left: 20px; }}
  .find {{ border-left: 4px solid #c77d12; background: #fffaf0; padding: 8px 14px; border-radius: 0 6px 6px 0; margin: 10px 0; font-size: 14px; }}
  .find b.h {{ color: #8a5a0c; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; margin: 10px 0; }}
  th, td {{ border: 1px solid var(--line); padding: 6px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #eef2f7; font-weight: 600; white-space: nowrap; }}
  td.k {{ font-weight: 600; background: #f7f9fc; white-space: nowrap; }}
  td.n {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  td.miss {{ background: #fff3d6; }}
  .wrap {{ overflow-x: auto; }}
  .stk {{ display: flex; gap: 2px; max-width: {W}px; border-radius: 4px; overflow: hidden; font-size: 12px; margin: 4px 0; }}
  .stk span {{ display: flex; align-items: center; justify-content: center; white-space: nowrap; overflow: hidden; min-width: 2px; }}
  .rowl {{ display: grid; grid-template-columns: 150px 1fr; align-items: center; gap: 10px; margin: 8px 0; font-size: 13px; }}
  .rowl .lab {{ text-align: right; }}
  .legend {{ font-size: 12.5px; color: var(--sub); margin: 6px 0; }}
  .sw {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: -1px; margin: 0 4px 0 12px; }}
  .br {{ display: grid; grid-template-columns: 260px 1fr; align-items: center; gap: 8px; margin: 6px 0; font-size: 13px; }}
  .br .lab {{ text-align: right; }}
  .br .tr {{ display: flex; align-items: center; height: 18px; }}
  .br .b {{ height: 18px; border-radius: 0 4px 4px 0; }}
  .br .v {{ margin-left: 6px; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .three {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 12px 0; }}
  .ly {{ border: 1px solid var(--line); border-radius: 8px; padding: 9px 12px; font-size: 13px; }}
  .ly b.h {{ display: block; font-size: 14.5px; }}
  .ly .role {{ display: block; color: #17574f; font-weight: 700; font-size: 12.5px; margin: 2px 0 4px; }}
  .ly .st {{ display: block; border-top: 1px dashed #e1e6ec; margin-top: 6px; padding-top: 4px; font-size: 12.5px; }}
  .ly.miss {{ border: 2px solid #c77d12; background: #fffaf0; }}
  .ly.main {{ border: 2px solid #2a78d6; background: #f3f8ff; }}
  @media (max-width: 860px) {{ .three {{ grid-template-columns: 1fr; }} .br {{ grid-template-columns: 1fr; }} .br .lab {{ text-align: left; }} }}
</style>
</head>
<body>
<div class="page">

<h1>整理: 2 億トークンのコーパスの組み立てと、足りないもの</h1>
<div class="meta">2026-11-21 改訂 / 継続事前学習のデータ / 前提: 主のコーパスは社内規定に相当するダミーの文書、学習は H200 × 4 枚の環境、必要量は約 2 億トークン(利用者の試行による)</div>

<div class="dec">
  <b class="h">確認待ちの事項(1 件)</b>: 隣接コーパスにも拡張を掛けて量を満たす方向(連休明けに利用者が確認する)。<br>
  <span class="cap">11/21 に決まった前提: 主は社内規定 約 2,000 ページに相当するダミーの文書(ボイラの設計規定、約 75 万トークン)。主の拡張は約 100 倍。リプレイは文献の例に合わせて 10% を想定する。リプレイのデータは全部を取得せず、必要な量だけを順に読み出して止める。</span>
</div>

<div class="lead">
  <b>要旨</b>
  <ul>
    <li>実際の主のコーパスは社内データである。検証では、社内規定 約 2,000 ページに相当するダミーの文書を主にする。この研究環境にある法令・通達と技報のコーパスは、<b>隣接コーパス</b>に当たる。</li>
    <li>隣接として持ち込めるのは、自社技報と公開の文書で、今ある分が約 439 万トークン、判断待ちの電力・原子力の公開文書を足して約 812 万トークンである。2 億トークンの 4% に当たる。</li>
    <li>リプレイは、まだ何も用意していない。文献の例は学習の 10% である。</li>
    <li>主は約 75 万トークンで、100 倍に拡張すると約 7,500 万トークンになる。リプレイを 10%(2,000 万)とすると、隣接は約 1 億 500 万トークンで、今ある原文(812 万)の約 13 倍に当たる。</li>
    <li>主の拡張は SPA を主力にし、文書をまたぐ文章は SoG の方式で足す。EntiGraph は 1 つの文書の中を掘る方式で、文書をまたがない。</li>
  </ul>
</div>

<h2><span class="no">図 1</span>3 つの層と現状</h2>
<div class="three">
  <div class="ly main"><b class="h">主(社内規定に相当するダミーの文書)</b><span class="role">知識を入れる対象</span>SPA で繰り返し書き換え、文書をまたぐ文章を足す。<span class="st">現状: これから作る。約 2,000 ページ、約 75 万トークン</span></div>
  <div class="ly miss"><b class="h">隣接コーパス</b><span class="role">分野の言葉と背景に慣らす</span>主の周りの分野の文書。知識を覚えさせる対象ではないので、原文が中心で、拡張は軽くてよい。<span class="st">現状: この研究環境のコーパスがこれに当たる。自社と公開で 439 万トークン</span></div>
  <div class="ly miss"><b class="h">リプレイ</b><span class="role">元の能力を保つ</span>一般の日本語の文章と、指示に答える形式のデータ。学習中に一定の割合で混ぜる。<span class="st">現状: 用意していない</span></div>
</div>
<div class="rowl"><span class="lab">今あるもの</span>{seg([('',75,'#2a78d6','#fff'),('',812,'#1baf7a','#fff'),('',19113,'#fff','#fff')],20000,h=22)}</div>
<div class="rowl"><span class="lab">2 億の内訳(想定)</span>{seg([('主 100 倍 7,500 万',7500,'#2a78d6','#fff'),('隣接 原文と拡張 1 億 500 万',10500,'#1baf7a','#fff'),('リプレイ 10%',2000,'#eda100','#1c2430')],20000,h=30)}</div>
<p class="cap">「今あるもの」は、主の原文 75 万(これから作るダミー)と隣接の原文 812 万。残りは拡張と、新たに集めるデータである。</p>

<h2><span class="no">図 2</span>内訳の想定と、生成が要る量</h2>
<div class="wrap"><table>
  <tr><th>層</th><th>量</th><th>原文</th><th>拡張</th><th>拡張の倍率</th></tr>
  <tr><td class="k">主</td><td class="n">7,500 万</td><td class="n">約 75 万(これから作るダミー)</td><td class="n">約 7,400 万</td><td>約 100 倍。SPA が主力で、文書をまたぐ文章を一部に足す</td></tr>
  <tr><td class="k">隣接</td><td class="n">1 億 500 万</td><td class="n">812 万(自社技報 338 万、法令・通達 101 万、判断待ちの公開文書 373 万)</td><td class="n">約 9,700 万</td><td>約 13 倍。確認待ち</td></tr>
  <tr><td class="k">リプレイ</td><td class="n">2,000 万</td><td class="n">公開のデータから読み出す</td><td class="n">なし</td><td>—</td></tr>
</table></div>
<div class="find"><b class="h">整理</b>: 生成が要る量は、主と隣接を合わせて約 1 億 7,000 万トークンである。隣接の拡張が、主の拡張より多くなる。隣接は知識を覚えさせる対象ではないので、1 つのチャンクを 13 通りに書き換える必要があるかは、確かめる余地がある。隣接の原文を増やせば、この倍率は下がる。</div>
<div class="wrap"><table style="max-width:{W}px">
  <tr><th>主の拡張の倍率</th><th>正答率(SPA の論文、別の課題)</th></tr>
  <tr><td>学習なし</td><td class="n">39.3%</td></tr>
  <tr><td>約 20 倍</td><td class="n">52.3%</td></tr>
  <tr><td>約 350 倍</td><td class="n">57.0%</td></tr>
</table></div>
<p class="cap">伸びの 7 割強は 20 倍までに出ており、100 倍はその先の緩やかな区間に当たる。</p>

<h2><span class="no">図 3</span>隣接コーパス: 持ち込める文書と量</h2>
<div class="legend"><span class="sw" style="background:{OWN};margin-left:0"></span>自社の文書<span class="sw" style="background:{PUB}"></span>法令・公開の文書<span class="sw" style="background:{TP}"></span>他社の文書(業務の学習には使わない)</div>
<div>{cand}</div>
<div class="wrap"><table>
  <tr><th>区分</th><th>今ある量</th><th>扱い</th><th>中身</th></tr>
  <tr><td class="k">自社の文書</td><td class="n">338 万トークン(613 万字)</td><td>持ち込む</td><td>自社技報 988 本。ボイラ関連 54 万、隣接 4 分野 91 万、その他の分野 193 万</td></tr>
  <tr><td class="k">法令・公開の文書</td><td class="n">101 万トークン(165 万字)</td><td>持ち込む</td><td>ボイラの法令・通達</td></tr>
  <tr><td class="k">公開の文書の追加候補</td><td class="n">373 万トークン</td><td>取り込みは判断待ち</td><td>電力・原子力の告示・内規、エネルギー白書、規則・ガイド</td></tr>
  <tr><td class="k">他社の文書</td><td class="n">127 万トークン(209 万字)</td><td class="miss">持ち込まない</td><td>他社の技報。掲載サイトの利用条件が営利目的の利用を禁じており、権利の台帳で「個人の検証に限る」としている</td></tr>
</table></div>
<div class="find"><b class="h">整理</b>: 隣接として確実に使えるのは 439 万トークン、判断待ちの公開文書を足して 812 万トークンである。隣接をどこまで増やすべきかに、文献の目安は無い。増やす場合の候補は、公開の文書(特許公報、白書、成果報告書。量と利用条件は未調査)と、主に近い分野の社内の文書である。主の分野が分かれば、自社技報 988 本のうちどの分野を厚くするかを選び直せる。</div>

<h2><span class="no">図 4</span>リプレイ: 役割と候補</h2>
<p>継続事前学習では、分野の文章だけを読ませ続けると、元の一般的な能力や、指示に答える形式が崩れることがある。リプレイは、学習中に一般のデータを一定の割合で混ぜて、これを防ぐ。EntiGraph の論文は、学習の各バッチを 10% の確率で一般のコーパス(RedPajama、10 億トークンから取り出す)に置き換えている。SPA の論文には、リプレイの記載が無い。</p>
<div class="wrap"><table>
  <tr><th>種類</th><th>役割</th><th>候補</th><th>研究環境にあるか</th><th>確認が要ること</th></tr>
  <tr><td class="k">一般の日本語の文章</td><td>言語の一般的な能力を保つ</td><td>日本語の百科事典の公開データ、公開の事前学習用コーパス</td><td>無い</td><td>利用条件(業務で使えるか)、取得の量</td></tr>
  <tr><td class="k">指示に答える形式のデータ</td><td>土台が指示学習済みのモデルなので、問いに答える形式を保つ</td><td>公開の日本語の指示データ</td><td>dolly の日本語版の前処理済みデータが 36MB ある</td><td>ほかの指示データの利用条件(商用の可否が分かれる)</td></tr>
  <tr><td class="k">土台のモデル自身の出力</td><td>土台の応答の仕方をそのまま保つ</td><td>一般の質問を土台のモデルに答えさせ、その問答をリプレイにする</td><td>作れる</td><td>権利の問題は無い。質問の集め方と量</td></tr>
</table></div>
<p><b>リプレイに使う予定のデータ(11/21 に確認)</b>: NVIDIA が公開している事前学習用のデータ 4 つである。合計は約 6.6 兆トークンで、リプレイに要る量(2,000 万トークン)の約 30 万倍ある。全部は取得せず、必要な量に達するまで順に読み出して止める。どの区分から何を取り出すかを決めればよい。</p>
<div class="wrap"><table>
  <tr><th>データ</th><th>トークン数</th><th>中身</th><th>リプレイでの使い道</th></tr>
  <tr><td class="k">Nemotron-CC-v2</td><td class="n">約 5 兆 8,700 億</td><td>英語の Web の文章 3 兆 3,598 億、その言い換え 1 兆 2,573 億、合成の問答 6,929 億、問答の 15 言語への翻訳 5,582 億</td><td>一般の文章と問答。日本語の翻訳分があれば優先する</td></tr>
  <tr><td class="k">Nemotron-Pretraining-SFT-v1</td><td class="n">約 3,360 億</td><td>指示に答える形式。数学 1,906 億、一般知識の選択問題 816 億、コード 585 億、一般 57 億</td><td>指示に答える形式を保つ分</td></tr>
  <tr><td class="k">Nemotron-CC-Math-v1</td><td class="n">約 1,330 億</td><td>Web の数学の文章</td><td>少量</td></tr>
  <tr><td class="k">Nemotron-Pretraining-Code-v1</td><td class="n">約 1,750 億</td><td>合成のコードの問答</td><td>少量、または使わない</td></tr>
</table></div>
<p class="cap">トークン数はデータの説明書の区分表からの集計で、NVIDIA 側のトークナイザでの値である。説明書どうしで数値が少し食い違う箇所がある。確認が要る点: 15 言語に日本語が入っているか(説明書に言語の一覧が無い)、利用条件(モデルの学習に限る同意が要る。合成の部分は Qwen や DeepSeek で生成されており、説明書はそれらのライセンスの要件が学習したモデルに及ぶ可能性に触れている)。</p>

<div class="find"><b class="h">整理</b>: 割合は EntiGraph の 10% を起点にし、一般の文章と指示の形式の両方を入れる。土台が指示学習済みのモデルであるため、生の文章だけのリプレイでは、問いに答える形式が保てるかが分からない。割合と中身の効果は、小さい規模の学習で一般能力の点検と並べて確かめる必要がある。リプレイのデータは社内データを含まないので、この研究環境で先に作って持ち込める。</div>

<h2><span class="no">図 5</span>拡張の方式の使い分け</h2>
<div class="wrap"><table>
  <tr><th>方式</th><th>材料</th><th>文書をまたぐか</th><th>使う層</th><th>状態</th></tr>
  <tr><td class="k">SPA</td><td>1 つのチャンク</td><td>またがない</td><td>主の拡張の主力。隣接には 1〜2 種類だけ軽く使う</td><td>第 2 版を実装済み。生成モデルの誤りが課題(規定の書き換えで 18 本中 4〜8 本)</td></tr>
  <tr><td class="k">EntiGraph</td><td>1 つの文書の中のエンティティの組</td><td>またがない(論文が明記)</td><td>主のうち、長くてエンティティが多い文書</td><td>旧グラフでの文章化を 7 月に実装。中継が一般語だと内容がつながらない問題があった</td></tr>
  <tr><td class="k">SoG</td><td>グラフでつながる 2 つのチャンク</td><td>またぐ</td><td>主の中の、文書をまたぐ文章</td><td>計画と試行まで。過給機の規定ではナレッジグラフを使う方式を試している</td></tr>
</table></div>

<h2><span class="no">図 6</span>この研究環境で先に用意できるもの</h2>
<div class="wrap"><table>
  <tr><th>用意するもの</th><th>中身</th><th>状態</th></tr>
  <tr><td class="k">隣接コーパス</td><td>自社と公開の文書だけで組んだコーパス(権利の区分つき)</td><td>組み立てのスクリプトは区分の指定に対応済み。電力・原子力の公開文書の取り込みは判断待ち</td></tr>
  <tr><td class="k">リプレイのデータ</td><td>NVIDIA の事前学習用データ 4 つから取り出す</td><td>未取得。日本語の有無と利用条件の確認、取り出す区分と量の決定から</td></tr>
  <tr><td class="k">主のダミーの文書</td><td>ボイラの設計規定 250〜300 本、事実の台帳、評価の設問</td><td>未着手。既存の架空文書の仕組みを土台にする</td></tr>
  <tr><td class="k">拡張の道具</td><td>SPA の第 2 版、文書をまたぐ文章の生成、点検</td><td>SPA は実装済み</td></tr>
</table></div>
<p class="cap">主がダミーの文書なので、拡張の生成はこの研究環境でも行える。常駐モデルの専有で、主の拡張 約 7,400 万トークンは約 6 日、隣接の拡張 約 9,700 万トークンは約 7.5 日の見積りになる(同時 8 本で毎秒 150 トークンの実測から)。</p>

<p class="cap">数値の出典: 今ある原文は corpus_v4_clean.jsonl(11/15)の権利の区分ごとの集計。トークン数は Gemma 4 12B のトークナイザで 3,000 チャンクを数えた実測の比(1 字 0.54〜0.61 トークン)。追加候補は 11/13〜16 の量の調査。EntiGraph(arXiv 2409.07431)と SPA(arXiv 2603.22213)の設定は、11/21 に本文を読んで確認した。内訳の案と所要は見積りである。</p>

</div>
</body>
</html>
'''
open(__import__('os').path.expanduser('~/docs/cpt-pipeline-guide/corpus-200m.html'),'w').write(html); print(len(html))
