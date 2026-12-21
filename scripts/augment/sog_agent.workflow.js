export const meta = {
  name: 'sog-agent-write',
  description: 'SoG の生成 (段階的な推論 CoT と対比による明確化 CC) を Sonnet のエージェントに書かせる (仕事のファイル 1 つにつき 1 体)',
  phases: [{ title: 'Write', detail: '仕事のファイルを読み、経路ごとに 1 本の文章をファイルに書く', model: 'sonnet' }],
}

// args: {runs: [{root: '<回の置き場の絶対パス>', n: <仕事の数>, from: <最初の仕事の番号 (省略時 1)>}, ...]}
// 仕事の作成と回収は scripts/augment/sog_agent_jobs.py (make → このワークフロー → collect)
const ITEMS = []
for (const r of args.runs) {
  for (let i = r.from || 1; i < (r.from || 1) + r.n; i++) ITEMS.push({ root: r.root, job: 'job_' + String(i).padStart(4, '0') })
}
const SCHEMA = {
  type: 'object',
  properties: { files_written: { type: 'number' }, note: { type: 'string' } },
  required: ['files_written'],
}

function prompt(it) {
  return `日本語で作業してください。継続事前学習用の学習データ (文書をまたいで知識を結び付ける文章) を書く仕事です。

次の仕事のファイルを最初から最後まで全部読み、そこに書かれた指示のとおりに文章を書いてください。
${it.root}/jobs/${it.job}.md

- 仕事のファイルには、役割・やること・書き出しの形・型 (cot / cc) ごとの決まり・断片をつなぐときの決まり・共通の制約と、複数の「経路」がある
- 経路ごとに、指定された型の文章を 1 本書き、その経路の見出しにある「書き出し先」のファイルに Write ツールで書く (1 経路 1 ファイル、先頭の行は「===== 鍵」)
- 断片に無い事実・数値・定め・つながりを混ぜないことが最も大事。数値・単位・以上/未満の別・委ね先は断片のとおりにする。断片どうしのつながりが断片から読み取れないときは因果を作らない
- 各断片の文書番号に一度は触れる。本文に「断片」という語を書かない
- すべての経路を同じ質で最後まで書く。途中で要約したり省いたりしない
- 仕事のファイル以外は読まない。書き出し先以外のファイルを作ったり変えたりしない

最後に、書いたファイルの数を files_written に入れて返してください。書けなかった経路があれば note に書いてください。`
}

phase('Write')
log(`仕事 ${ITEMS.length} 個 (${args.runs.map(r => r.root.split('/').pop() + ':' + r.n).join(', ')})`)
let done = 0
const results = await pipeline(ITEMS, it =>
  agent(prompt(it), { label: it.root.split('/').pop() + '/' + it.job, phase: 'Write', model: 'sonnet', schema: SCHEMA })
    .then(r => { done++; if (done % 25 === 0) log(`${done}/${ITEMS.length} 仕事が終わった`); return { ...it, ...(r || { files_written: 0, note: 'null' }) } },
          e => ({ ...it, files_written: 0, note: 'error: ' + e.message })))
const failed = results.filter(r => !r || !r.files_written)
log(`完了 ${results.length - failed.length}/${ITEMS.length}、書けなかった仕事 ${failed.length}`)
return { total: ITEMS.length, written: results.reduce((s, r) => s + (r.files_written || 0), 0),
         failed: failed.map(r => r && (r.root.split('/').pop() + '/' + r.job)), notes: results.filter(r => r && r.note).map(r => r.job + ': ' + r.note) }
