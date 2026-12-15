#!/usr/bin/env python3
"""ダミー文書の図 (PNG) を画像の読めるモデルに読ませて文章にし、図の元データ (SVG の文字) と突き合わせる。

使い方:
  python3 scripts/dummy/fig_to_text.py --figs data/dummy_main_v3/figs --out data/dummy_main_v3/figs_text_qwen36.jsonl \
      --base-url http://localhost:8014/v1 --model qwen3.6-35b-a3b
測るもの (図 1 枚ごと):
  値の再現率   = 図にある数値のうち、読み取りに出てくる割合
  名前の再現率 = 図にある文字 (数値を含まない行) のうち、読み取りに出てくる割合
  図に無い数値 = 読み取りにあって図に無い数値の個数
"""
import argparse, base64, json, re, sys, time, urllib.request
from pathlib import Path

PROMPT = "この図に書かれている項目名と値を、もれなく「項目名: 値」の形で 1 行ずつ書き出してください。図に無いことは書かないでください。"
# 第 2 版 (2026-11-22): 第 1 版は値の付かない文字 (機器名・手順の箱) と並びが文章にならなかった
PROMPT2 = """この図は社内の設計規定の図であり、題名は「{caption}」である。図を見られない人に図の内容が伝わるように、図に書かれていることを日本語の文章 (である体) で書き出してください。

書くこと:
1. 図に描かれている機器・部位・手順の箱の名前をすべて挙げる。矢印や線でつながっているものは、つながっている順に書く。
2. 図に書かれている項目名と値をすべて書く。1 つの値につき 1 文とし、「項目名は値である。」の形で書く。値は単位や「以上」「以下」も含めて図のとおりに書く。

守ること:
- 図の文字は一字一句そのまま使う。言い換えない。
- 図に書かれていないこと、推測、説明、前置き、見出し、箇条書きの記号は書かない。"""
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
import unicodedata
norm = lambda s: re.sub(r"[\s,　\u200b]", "", unicodedata.normalize("NFKC", s))


def svg_texts(p: Path) -> list[str]:
    s = p.read_text(encoding="utf-8")
    import html as _h
    return [t for t in (_h.unescape(re.sub(r"<[^>]+>", "", x)).replace("\u200b", "").strip() for x in re.findall(r"<text[^>]*>(.*?)</text>", s, re.S)) if t]


# 第 3 版 (2026-11-22): 第 2 版は番号付きの指示がグラフの図 9 枚で見出しとして書き写された。指示を 1 段落にし、グラフの書き方を足した
PROMPT3 = """この図は社内の設計規定の図であり、題名は「{caption}」である。図を見られない人に図の内容が伝わるように、図に書かれている文字と値を、すべて日本語の文 (である体) にしてください。

機器や手順の箱が矢印や線でつながっている図では、まず箱の名前をつながっている順に挙げる文を書く。グラフでは、まず縦軸と横軸が何を表すかを書く。そのあとに、図に書かれている値を 1 つにつき 1 文で「項目名は値である。」の形で書く。値は単位や「以上」「以下」も含めて図のとおりに書き、図の文字は言い換えずにそのまま使う。

出力は図の内容を述べる文だけにする。この依頼の文を書き写さない。図に書かれていないこと、推測、説明、前置き、見出し、箇条書きの記号は書かない。"""


def captions(html_dir: Path) -> dict[str, str]:
    """HTML の図の説明から題名を取る (鍵は図の名前 A502-F1)"""
    caps = {}
    for h in html_dir.glob("*.html"):
        m = re.search(r'<figure>\s*<img alt="([^"]*)"', h.read_text(encoding="utf-8"))
        if m:
            caps[h.stem.split("-", 1)[1] + "-F1"] = re.sub(r"^(図\s*\d+\s*)+", "", m.group(1)).strip()
    return caps


def ask(base, model, png: Path, max_tokens: int, prompt: str = PROMPT) -> tuple[str, dict]:
    b = base64.b64encode(png.read_bytes()).decode()
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}},
                                                      {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return r["choices"][0]["message"]["content"], r["usage"]


def score(texts: list[str], out: str) -> dict:
    o = norm(out)
    nums = [norm(n) for t in texts for n in NUM.findall(norm(t))]
    names = [t for t in texts if not NUM.search(t)]
    out_nums = [norm(n) for n in NUM.findall(o)]
    miss_v = [n for n in nums if n not in out_nums]
    miss_n = [t for t in names if norm(t) not in o]
    extra = [n for n in out_nums if n not in nums]
    return dict(values=len(nums), values_hit=len(nums) - len(miss_v), names=len(names), names_hit=len(names) - len(miss_n),
                extra_numbers=extra, missed_values=miss_v, missed_names=miss_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=900); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt-version", type=int, default=1, choices=[1, 2, 3]); ap.add_argument("--html", default="", help="題名を取る HTML の置き場 (第 2 版で使う)")
    a = ap.parse_args()
    figs = sorted(p for p in Path(a.figs).glob("*.png"))
    if a.limit: figs = figs[: a.limit]
    done = {}
    if Path(a.out).exists():
        done = {json.loads(l)["fig"]: json.loads(l) for l in open(a.out, encoding="utf-8")}
    caps = captions(Path(a.html)) if a.html else {}
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fh:
        for i, png in enumerate(figs, 1):
            if png.stem in done: continue
            cap = caps.get(png.stem, "")
            prompt = PROMPT if a.prompt_version == 1 else (PROMPT2 if a.prompt_version == 2 else PROMPT3).format(caption=cap)
            try:
                out, usage = ask(a.base_url, a.model, png, a.max_tokens, prompt)
            except Exception as e:  # 1 枚の失敗で全体を止めない。失敗は記録に残す
                rec = dict(fig=png.stem, error=repr(e)[:300])
            else:
                rec = dict(fig=png.stem, model=a.model, prompt_version=a.prompt_version, caption=cap, text=out, usage=usage, **score(svg_texts(png.with_suffix(".svg")), out))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush(); done[png.stem] = rec
            if i % 20 == 0: print(f"  {i}/{len(figs)}  {time.time()-t0:.0f}s", file=sys.stderr)
    rs = [r for r in done.values() if "error" not in r]; er = [r for r in done.values() if "error" in r]
    V = sum(r["values"] for r in rs); VH = sum(r["values_hit"] for r in rs); N = sum(r["names"] for r in rs); NH = sum(r["names_hit"] for r in rs)
    print(f"図 {len(done)} 枚 (失敗 {len(er)})")
    print(f"値の再現率   {100*VH/max(V,1):.1f}%  ({VH}/{V})")
    print(f"名前の再現率 {100*NH/max(N,1):.1f}%  ({NH}/{N})")
    print(f"値をすべて読めた図 {sum(r['values_hit']==r['values'] for r in rs)}/{len(rs)}")
    echo = [r["fig"] for r in rs if re.search(r"すべて挙げる|すべて書く|書き写さない|図を見られない人", r["text"])]
    lines = [l for r in rs for l in r["text"].split("\n") if l.strip()]
    print(f"依頼の文を書き写した図 {len(echo)}/{len(rs)} {echo[:12]}")
    print(f"文で終わる行 {100*sum(l.rstrip().endswith('。') for l in lines)/max(len(lines),1):.1f}%  ({len(lines)} 行)")
    print(f"図に無い数値を書いた図 {sum(bool(r['extra_numbers']) for r in rs)}/{len(rs)}  (数値 {sum(len(r['extra_numbers']) for r in rs)} 個)")


if __name__ == "__main__":
    main()
