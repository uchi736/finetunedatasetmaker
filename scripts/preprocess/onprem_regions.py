#!/usr/bin/env python3
"""機体内の前処理の 2 段目と 3 段目(Azure Document Intelligence の置き換え、2026-11-08 試作)。

  1 段目 Nemotron Parse(別途。nemotron-parse CLI の *.json: blocks の class・bbox(0〜1)・text)
  2 段目 軽量 VLM(gemma-4 E4B): 本文以外の領域を切り出して 1 枚ずつ見せ、種類と扱いを短い JSON で返させる。
         Nemotron Parse の既知の誤り(ページの大半を占める Table・文字なのに Picture)もここで見つける
  3 段目 VLM(gemma-4 26B): 扱いが「図として説明」「表として書き起こす」の領域だけ、領域に合った指示で文章化する
  本文(Text・Section-header 等)は、PDF に文字層があれば領域内の文字層を使い、無ければ Nemotron Parse の文字を使う

使い方(コンテナ cpt-pipeline-onprem:dev、--network host):
  python onprem_regions.py --pdf <PDF> --page <1 始まり> --image <ページ画像> --parse <nemotron の json> --out <出力 json>
     [--light-url http://localhost:8030/v1 --light-model google/gemma-4-E4B-it]   # 2 段目(既定は 26B が代役)
     [--vlm-url http://localhost:8000/v1 --vlm-model google/gemma-4-26B-A4B-it]   # 3 段目
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time

import fitz
import requests
from PIL import Image

TEXT_CLASSES = {"Text", "Section-header", "Title", "List-item", "Page-header", "Page-footer", "Footnote", "Caption", "Formula"}
REGION_CLASSES = {"Picture", "Table", "Chart"}
DROP_CLASSES = {"Page-header", "Page-footer"}   # 学習データには入れない(柱・ノンブル)

TRIAGE_PROMPT = """これは技術文書の 1 ページから切り出した領域の画像である。文書解析器はこの領域を「{cls}」と判定した。
画像を見て、次の JSON だけを返す(説明文は不要):
{{"種類": "写真|人物写真|系統図・構成図|グラフ|表|数式|文字だけ(図ではない)|ロゴ・装飾",
  "扱い": "捨てる|本文として読む|表として書き起こす|図として説明する|キャプションだけ残す",
  "理由": "15 字以内"}}
判断の目安: 機器の写真や人物写真は文字にしても知識にならないので「キャプションだけ残す」か「捨てる」。
系統図・構成図・グラフは中身を文章にする価値があるので「図として説明する」。表は「表として書き起こす」。
画像の大半が文字の段落や日付・番号の行なら「文字だけ(図ではない)」「本文として読む」。"""

# 扱いは種類から規則で決める(2026-11-08: E4B と 26B は種類では 6/6 一致したが、写真の扱いで割れた。扱いを方針として固定する)
ACTION_BY_KIND = {"写真": "キャプションだけ残す", "人物写真": "捨てる", "系統図・構成図": "図として説明する", "グラフ": "図として説明する",
                  "表": "表として書き起こす", "数式": "本文として読む", "文字だけ(図ではない)": "本文として読む", "ロゴ・装飾": "捨てる"}

DESCRIBE_PROMPT = {
    "系統図・構成図": "この図は技術文書の{cap}である。図に描かれた機器・部品の名前と、それらのつながり・流れの向きを、日本語の文章で正確に説明する。"
                      "図に書かれた文字はそのまま使い、図に無いことは書かない。300 字以内。",
    "グラフ": "このグラフは技術文書の{cap}である。軸の名前と単位、系列、読み取れる値の範囲と傾向を、日本語の文章で正確に説明する。"
              "読み取れない値は推測しない。300 字以内。",
    "_default": "この図は技術文書の{cap}である。図の内容を、図に書かれた文字を使って日本語の文章で正確に説明する。図に無いことは書かない。300 字以内。",
}
TABLE_PROMPT = ("この画像は技術文書の{cap}である。表を Markdown の表として正確に書き起こす。結合されたセルは各行に値を繰り返す。"
                "単位や注記も残す。表に無いことは書かない。Markdown の表だけを返す。")


def b64png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def chat(url: str, model: str, prompt: str, img: Image.Image, max_tokens: int = 800) -> tuple[str, float]:
    t0 = time.time()
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64png(img)}},
                {"type": "text", "text": prompt}]}]}
    r = requests.post(url.rstrip("/") + "/chat/completions", json=body, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip(), round(time.time() - t0, 1)


def parse_json(s: str) -> dict:
    m = re.search(r"\{.*\}", s, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def crop(img: Image.Image, bbox, pad: float = 0.005) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = bbox
    return img.crop((max(0, int((x0 - pad) * w)), max(0, int((y0 - pad) * h)), min(w, int((x1 + pad) * w)), min(h, int((y1 + pad) * h))))


def text_layer(page: fitz.Page, bbox) -> str:
    r = page.rect
    x0, y0, x1, y1 = bbox
    clip = fitz.Rect(r.x0 + x0 * r.width, r.y0 + y0 * r.height, r.x0 + x1 * r.width, r.y0 + y1 * r.height)
    return page.get_text("text", clip=clip).strip()


def nearest_caption(blocks, i) -> str:
    """領域の直後(なければ直前)の Caption の文字"""
    for j in list(range(i + 1, min(i + 3, len(blocks)))) + list(range(i - 1, max(i - 3, -1), -1)):
        if blocks[j].get("class") == "Caption":
            return re.sub(r"\*\*", "", blocks[j].get("text") or "").split("Fig.")[0].split("Table")[0].strip()
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--parse", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--light-url", default="http://localhost:8000/v1")
    ap.add_argument("--light-model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--vlm-url", default="http://localhost:8000/v1")
    ap.add_argument("--vlm-model", default="google/gemma-4-26B-A4B-it")
    a = ap.parse_args()

    img = Image.open(a.image).convert("RGB")
    page = fitz.open(a.pdf)[a.page - 1]
    has_text_layer = len(page.get_text().strip()) > 50
    pj = json.load(open(a.parse, encoding="utf-8"))
    blocks = pj.get("blocks") if isinstance(pj, dict) else pj
    out = {"pdf": a.pdf, "page": a.page, "text_layer": has_text_layer, "light_model": a.light_model, "vlm_model": a.vlm_model,
           "regions": [], "document": ""}
    doc_parts = []
    for i, b in enumerate(blocks):
        cls, bbox, ptext = b.get("class"), b.get("bbox"), (b.get("text") or "").strip()
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) if bbox else 0
        reg = {"i": i, "class": cls, "bbox": bbox, "area": round(area, 3), "parse_text": ptext}
        if cls in DROP_CLASSES or (cls == "Text" and re.fullmatch(r"[\s\-–—()()0-9０-９]{1,8}", ptext or "")):
            reg["action"] = "捨てる(柱・ノンブル)"   # ページ番号だけの Text も Nemotron Parse は本文と判定するので捨てる
        elif cls in TEXT_CLASSES:
            lt = text_layer(page, bbox) if has_text_layer else ""
            reg["text"] = lt or ptext
            reg["text_source"] = "文字層" if lt else "Nemotron Parse"
            reg["action"] = "本文"
            if cls != "Caption":
                doc_parts.append(reg["text"])
        elif cls in REGION_CLASSES:
            c = crop(img, bbox)
            raw, sec = chat(a.light_url, a.light_model, TRIAGE_PROMPT.format(cls=cls), c, max_tokens=200)
            tri = parse_json(raw)
            reg.update(triage=tri, triage_raw=raw, triage_sec=sec)
            kind = tri.get("種類", "")
            act = ACTION_BY_KIND.get(kind) or tri.get("扱い", "")   # 種類が想定外の時だけモデルの扱いを使う
            reg["model_action"] = tri.get("扱い", "")
            cap = nearest_caption(blocks, i)
            reg["caption"] = cap
            if cls == "Table" and area > 0.6:
                act = "本文として読む"   # ページの大半を占める表は外枠の取り違えとみなす(表ベンチの観測)
                reg["override"] = "ページの 6 割超を占める表は外枠の取り違えとして本文扱い"
            reg["action"] = act
            if act == "本文として読む":
                lt = text_layer(page, bbox) if has_text_layer else ""
                reg["text"] = lt or ptext
                reg["text_source"] = "文字層" if lt else "Nemotron Parse"
                doc_parts.append(reg["text"])
            elif act == "表として書き起こす":
                txt, s2 = chat(a.vlm_url, a.vlm_model, TABLE_PROMPT.format(cap=cap or "表"), c, max_tokens=1500)
                reg.update(text=txt, vlm_sec=s2)
                doc_parts.append((cap + "\n" if cap else "") + txt)
            elif act == "図として説明する":
                prompt = DESCRIBE_PROMPT.get(kind, DESCRIBE_PROMPT["_default"]).format(cap=cap or "図")
                txt, s2 = chat(a.vlm_url, a.vlm_model, prompt, c, max_tokens=700)
                reg.update(text=txt, vlm_sec=s2)
                doc_parts.append((cap + "\n" if cap else "") + txt)
            elif act == "キャプションだけ残す" and cap:
                doc_parts.append(cap)
        out["regions"].append(reg)
        print(f"[{i}] {cls:<15} {reg.get('action','')}", flush=True)
    out["document"] = "\n\n".join(p for p in doc_parts if p)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
