#!/usr/bin/env python3
"""専門用語辞書を terminology-dict(CustomTools のコンテナ、:8765)の API から、拡張のスクリプトが読む terms.json の形に書き出す。

辞書の正は terminology-dict のデータベース terminology(2026-11-09 から)。拡張(scripts/augment/expand_*.py)は従来どおり
data/dict/terms.json を読むので、拡張の前にこれで書き出す。
  形: {"terms": [{"headword", "definition", "brief_definition", "synonyms", "domain", "confidence", "rejection_reason"}]}
  confidence は確信度(high / middle / low / なし)を数値にする: high・なし 1.0、middle 0.7、low 0.4

使い方(--network host のコンテナか、ホストで):
  TERM_API_KEY=<鍵> python scripts/dict/export_terms.py --dictionary boiler --out data/dict/terms.json
  鍵は ~/CustomTools/domain-terminology-dictionary/.env の API_KEY(画面に出さない)
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

LEVEL_TO_CONF = {"high": 1.0, "middle": 0.7, "low": 0.4, None: 1.0}


def fetch_all(base: str, key: str, dictionary: str, page: int = 500) -> list:
    out, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"dictionary": dictionary, "limit": page, "offset": offset})
        req = urllib.request.Request(f"{base}/dict/terms?{q}", headers={"Authorization": f"Bearer {key}"})
        d = json.load(urllib.request.urlopen(req, timeout=60))
        out += d["items"]
        offset += len(d["items"])
        if not d["items"] or offset >= d["total"]:
            return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dictionary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=os.getenv("TERM_API_BASE", "http://127.0.0.1:8765"))
    a = ap.parse_args()
    key = os.environ["TERM_API_KEY"]
    items = fetch_all(a.base, key, a.dictionary)
    terms = [{"headword": t["headword"], "definition": t.get("definition") or "", "brief_definition": t.get("brief_definition") or "",
              "synonyms": t.get("synonyms") or [], "domain": t.get("domain") or "一般",
              "confidence": LEVEL_TO_CONF.get(t.get("confidence_level"), 1.0), "rejection_reason": None} for t in items]
    terms.sort(key=lambda t: t["headword"])
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"terms": terms, "source": f"terminology-dict {a.base} dictionary={a.dictionary}"}, f, ensure_ascii=False, indent=1)
    print(f"[export] {len(terms)} 語 → {a.out}(短い定義あり {sum(1 for t in terms if t['brief_definition'])} 語)")


if __name__ == "__main__":
    main()
