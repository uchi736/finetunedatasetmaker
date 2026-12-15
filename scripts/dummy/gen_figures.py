#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""台帳の図の指定から、図を SVG で描かせる (2026-11-22)。

1 つの図について:
  1. 台帳の図 (題、種類、描き方の説明、図の中に書く値) を渡して、Claude API に SVG を書かせる
  2. 機械で確かめる: SVG として読める、外部の参照やスクリプトが無い、図の中に書く値とその名前が全部入っている、
     台帳に無い「数値 + 単位」が無い、一般の用語を使っていない
  3. 不合格なら、理由を添えて描き直させる (上限 --max-rounds 回)。合格したものだけ <root>/figs/<図の id>.svg に書く
画像 (PNG) にするのは render_figures.py (ブラウザで描画する)。

  ANTHROPIC_API_KEY=... python3 scripts/dummy/gen_figures.py [--root data/dummy_main] [--docs SDB-P108 ...] [--workers 4] [--budget 5]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_check import has_value  # noqa: E402
from gen_ledger import PRICE  # noqa: E402
from ledger import NUM_UNIT, ROOT, Ledger, norm  # noqa: E402

SYSTEM = """あなたは、ボイラの製造会社の設計部門で、設計規定に載せる図を描く製図の担当者である。与えられた図の指定から、図を 1 枚、SVG で描く。

## 決まり
1. 出力は SVG だけにする (<svg ...> から </svg> まで)。前置きや説明、コードの囲みを付けない
2. <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 520"> とし、最初に白い背景の長方形を置く
3. 線は黒か濃い灰色、線の太さは 1.5〜2.5。塗りは白か薄い灰色。色は多くても 2 色までにする。技術文書の線画の調子にする
4. 文字は <text> で書き、font-family="sans-serif"、大きさは 15〜20。文字どうし、文字と線が重ならないように置く。文字は図の枠 (800 × 520) からはみ出さない
5. 「図の中に書く値」は、名前 (label) と値 (value) を、どちらも一字も変えずに図の中に書く。寸法図では寸法線と矢印で、流れ図では箱の中か矢印の脇に、グラフでは軸や線の脇に書く
6. 指定に無い「単位の付いた数値」を書かない。グラフの軸の目盛りに数値を振らない (指定の値だけを書く)
7. 図の題は書かない (題は図の下に別に付く)
8. 画像の埋め込み、外部の参照、スクリプト、アニメーションを使わない。使ってよい要素は svg、g、defs、marker、rect、line、polyline、polygon、path、circle、ellipse、text、tspan だけである
9. 寸法図は、部品の断面や外形を簡単な線で描く。手順の流れ図は、箱と矢印で上から下、または左から右へ流す。グラフは、縦軸と横軸、線を描く。系統図は、機器を箱や記号で描き、線でつなぐ
"""
ALLOWED = {"svg", "g", "defs", "marker", "rect", "line", "polyline", "polygon", "path", "circle", "ellipse", "text", "tspan"}


def check_svg(svg: str, fg: dict, world: dict) -> list[str]:
    E = []
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        return [f"SVG として読めない: {e}"]
    tag = lambda el: el.tag.split("}")[-1]
    if tag(root) != "svg" or "viewBox" not in root.attrib:
        E.append("一番外が <svg viewBox=...> でない")
    bad = sorted({tag(el) for el in root.iter()} - ALLOWED)
    if bad:
        E.append(f"使ってはいけない要素がある: {bad}")
    if re.search(r"href\s*=|<script|url\(\s*['\"]?https?:", svg):
        E.append("外部の参照かスクリプトがある")
    texts = ["".join(el.itertext()) for el in root.iter() if tag(el) == "text"]
    blob = norm(" ".join(texts))
    for it in fg["items"]:
        if not has_value(it["value"], blob):
            E.append(f"図の中に、値「{it['value']}」({it['label']}) が無い (一字も変えずに書く)")
        if norm(it["label"]) not in blob:
            E.append(f"図の中に、名前「{it['label']}」が無い (値と並べて書く)")
    allowed = {m.group(0) for it in fg["items"] for m in NUM_UNIT.finditer(norm(it["value"] + " " + it["label"]))}
    extra = sorted({m.group(0) for m in NUM_UNIT.finditer(blob)} - allowed)
    if extra:
        E.append(f"指定に無い数値がある: {extra[:6]}")
    std = [g["std"] for g in world.get("glossary", []) if norm(g["std"]) in blob]
    if std:
        E.append(f"一般の用語を書いている: {std} (社内の用語で書く)")
    for it in fg["items"]:
        if sum(norm(it["label"]) in norm(x) for x in texts) > 1:
            E.append(f"名前「{it['label']}」を 2 回書いている (1 回だけにする)")
    if len(texts) < len(fg["items"]):
        E.append("文字が少なすぎる")
    if len(svg) > 20000:
        E.append("SVG が長すぎる (簡単な線画にする)")
    return E


def main():
    ap = argparse.ArgumentParser(description="台帳の図の指定から SVG を描かせる")
    ap.add_argument("--root", default=str(ROOT / "data/dummy_main"))
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--docs", nargs="*")
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--fix-layout", action="store_true", help="render_figures.py が見つけた文字の重なり・はみ出しのある図を、描き直させる")
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic(max_retries=4)
    root = Path(a.root); L = Ledger(root); out = root / "figs"; out.mkdir(parents=True, exist_ok=True)
    layout = json.load(open(root / "figs_layout.json", encoding="utf-8")) if a.fix_layout and (root / "figs_layout.json").exists() else {}
    jobs = [(doc, i, fg) for doc, d in sorted(L.docs.items()) if not a.docs or doc in a.docs for i, fg in enumerate(d.get("figures", []), 1)
            if (layout.get(fg["id"]) if a.fix_layout else not (out / f"{fg['id']}.svg").exists())]
    lock = threading.Lock(); use = dict(inp=0, out=0, cread=0, cwrite=0)
    cost = lambda: sum(use[k] * PRICE[a.model][k] for k in use) / 1e6
    gl = "、".join(f"{g['term']} (一般には {g['std']})" for g in L.world.get("glossary", []))
    system = [{"type": "text", "text": SYSTEM + "\n## 社内の用語 (図の中の文字も、社内の用語で書く。一般の用語は書かない)\n" + gl, "cache_control": {"type": "ephemeral"}}]

    def work(job):
        doc, i, fg = job
        base = (f"次の図を描いてください。\n\n文書: {doc} {L.docs[doc]['title']}\n図の題: {fg['caption']}\n図の種類: {fg.get('kind', '寸法図')}\n描き方: {fg.get('drawing', '')}\n\n"
                "図の中に書く値 (名前と値を、どちらも書く):\n" + "\n".join(f"- {it['label']}: {it['value']}" for it in fg["items"]))
        errors, prev = [], None
        if a.fix_layout:                                     # 画像にして見つかった重なりを、最初の不合格の理由として渡す
            errors = layout[fg["id"]] + ["文字どうしが重ならず、線の上にも載らないように、文字の位置を空いた所へ動かす"]
            prev = (out / f"{fg['id']}.svg").read_text(encoding="utf-8")
        for rnd in range(1, a.max_rounds + 1):
            user = base if not errors else base + "\n\n前回の図は、次の点で点検に通らなかった。直して、SVG の全体をもう一度出力してください。\n" + "\n".join(f"- {e}" for e in errors) + "\n\n前回の SVG:\n" + prev
            try:
                r = client.messages.create(model=a.model, max_tokens=12000, system=system, messages=[{"role": "user", "content": user}], output_config={"effort": "medium"})
            except anthropic.RateLimitError:
                return fg["id"], rnd, ["利用の上限に当たった"]
            except anthropic.APIStatusError as e:
                return fg["id"], rnd, [f"API の誤り {e.status_code}: {str(e)[:120]}"]
            except anthropic.APIConnectionError:
                return fg["id"], rnd, ["接続できない"]
            with lock:
                u = r.usage; use["inp"] += u.input_tokens; use["out"] += u.output_tokens
                use["cread"] += getattr(u, "cache_read_input_tokens", 0) or 0; use["cwrite"] += getattr(u, "cache_creation_input_tokens", 0) or 0
            text = "".join(b.text for b in r.content if b.type == "text")
            m = re.search(r"<svg.*</svg>", text, flags=re.S)
            if r.stop_reason != "end_turn" or not m:
                errors, prev = [f"SVG が最後まで出力されていない ({r.stop_reason})"], text[:3000]; continue
            prev = m.group(0)
            errors = check_svg(prev, fg, L.world)
            if not errors:
                (out / f"{fg['id']}.svg").write_text(prev, encoding="utf-8")
                return fg["id"], rnd, []
        return fg["id"], a.max_rounds, errors

    t0 = time.time(); ok = 0; ng = {}
    print(f"描く図 {len(jobs)} 枚。モデル {a.model}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = []
        for j in jobs:
            if cost() >= a.budget:
                print(f"   ! 費用が上限 {a.budget} ドルに達したので、残りは始めない", flush=True); break
            futs.append(ex.submit(work, j)); time.sleep(0.2)
        for fu in cf.as_completed(futs):
            fid, rnd, errs = fu.result()
            if errs:
                ng[fid] = errs; print(f"   [NG] {fid}: {rnd} 回で合格せず。" + " / ".join(e[:70] for e in errs[:3]), flush=True)
            else:
                ok += 1; print(f"   [ok] {fid}: {rnd} 回目で合格 (累計 {cost():.2f} ドル)", flush=True)
    json.dump(dict(model=a.model, made=ok, failed=ng, usage=use, cost_usd=round(cost(), 4), seconds=round(time.time() - t0)),
              open(root / "figs_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"== 終わり: 合格 {ok} 枚・不合格 {len(ng)} 枚、{round(time.time() - t0)} 秒、約 {cost():.3f} ドル", flush=True)
    sys.exit(1 if ng else 0)


if __name__ == "__main__":
    main()
