export const meta = {
  name: 'spa-agent-passes',
  description: 'SPA の拡張の巡 (複数) を Sonnet のエージェントに書かせる (仕事のファイル 1 つにつき 1 体)',
  phases: [{ title: 'Write', detail: '仕事のファイルを読み、チャンクごとに 7 型の書き換えをファイルに書く', model: 'sonnet' }],
}

// args: {passes: [{root: '<巡の置き場の絶対パス>', n: <仕事の数>}, ...]}
const ITEMS = []
for (const p of args.passes) {
  for (let i = 1; i <= p.n; i++) ITEMS.push({ root: p.root, job: 'job_' + String(i).padStart(4, '0') })
}
const SCHEMA = {
  type: 'object',
  properties: { files_written: { type: 'number' }, note: { type: 'string' } },
  required: ['files_written'],
}

function prompt(it) {
  return `日本語で作業してください。継続事前学習用の学習データ (原文の書き換え) を書く仕事です。

次の仕事のファイルを最初から最後まで全部読み、そこに書かれた指示のとおりに書き換えを作ってください。
${it.root}/jobs/${it.job}.md

- 仕事のファイルには、役割・やること・書き出しの形・7 つの型の決まり・共通の制約と、複数のチャンクがある
- チャンクごとに 7 本 (7 つの型) を書き、そのチャンクの見出しにある「書き出し先」のファイルに Write ツールで書く (1 チャンク 1 ファイル)
- チャンクに「重点」があるときは、文章全体を踏まえたうえでその部分を中心に書く
- 原文に無い事実・数値・定め・説明を混ぜないことが最も大事。数値・単位・以上/未満の別・委ね先は原文どおりにする
- すべてのチャンクを同じ質で最後まで書く。途中で要約したり省いたりしない
- 仕事のファイル以外は読まない。書き出し先以外のファイルを作ったり変えたりしない

最後に、書いたファイルの数を files_written に入れて返してください。書けなかったチャンクがあれば note に書いてください。`
}

phase('Write')
log(`仕事 ${ITEMS.length} 個 (${args.passes.map(p => p.root.split('/').pop() + ':' + p.n).join(', ')})`)
let done = 0
const results = await pipeline(ITEMS, it =>
  agent(prompt(it), { label: it.root.split('/').pop() + '/' + it.job, phase: 'Write', model: 'sonnet', schema: SCHEMA })
    .then(r => { done++; if (done % 25 === 0) log(`${done}/${ITEMS.length} 仕事が終わった`); return { ...it, ...(r || { files_written: 0, note: 'null' }) } },
          e => ({ ...it, files_written: 0, note: 'error: ' + e.message })))
const failed = results.filter(r => !r || !r.files_written)
log(`完了 ${results.length - failed.length}/${ITEMS.length}、書けなかった仕事 ${failed.length}`)
return { total: ITEMS.length, failed: failed.map(r => r && (r.root.split('/').pop() + '/' + r.job)) }
