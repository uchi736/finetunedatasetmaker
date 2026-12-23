# LLM継続事前学習データセット作成パイプライン

PDFから継続事前学習（CPT）用のJSONLデータセットを作成し、データ拡張・パッキングを行うツール群です。

## フォルダ構成

```
cpt-data-pipeline/
├── scripts/
│   ├── batch_pipeline.py             # PDFフォルダ一括処理パイプライン（推奨）
│   ├── pipeline.py                   # 単一PDF向けステップ指定パイプライン
│   ├── prompts.py                    # LLM拡張用プロンプト集
│   ├── llm_factory.py                # LLMクライアント生成
│   ├── extract/
│   │   └── datasetmaker.py           # PDF→JSONL変換（PyMuPDF / Azure DI）
│   ├── augment/
│   │   ├── expand_dictionary.py      # 辞書から用語定義テキスト生成
│   │   ├── expand_from_dict.py       # 辞書→学習データ変換
│   │   ├── expand_elaboration.py     # 専門用語に説明追加
│   │   ├── expand_generalized.py     # 専門用語→一般用語置換
│   │   ├── expand_keywords.py        # キーワード抽出・説明
│   │   ├── expand_qa_difficult.py    # 専門QA生成（LLM使用）
│   │   ├── expand_to_english.py      # 英語翻訳（LLM使用）
│   │   └── expand_graph_relations.py # ナレッジグラフ関係性テキスト化（LLM使用）
│   └── preprocess/
│       ├── azure_di_processor.py     # Azure Document Intelligence処理
│       ├── clean_text.py             # テキストクリーニング
│       ├── pack_sequences.py         # シーケンスパッキング
│       └── preprocess_dataset.py     # Dolly-JAフォーマット変換
├── tools/
│   ├── jsonl_viewer.py               # Streamlit JSONLビューアー
│   └── pipeline_app.py               # Streamlit パイプラインUI
├── data/
│   ├── input/                        # 入力PDF
│   ├── output/                       # 出力JSONL
│   ├── dict/terms.json               # 専門用語辞書
│   └── graph/graph.json              # ナレッジグラフ
├── .env                              # 環境変数（API Key等）
├── .streamlit/config.toml            # Streamlit設定
├── requirements.txt
└── README.md
```

## 処理フロー

```mermaid
flowchart TD
    subgraph P1["Phase 1: 抽出"]
        PDF[("data/input/*.pdf")]
        DI["Azure Document Intelligence<br/>(azure_di_processor.py)"]
        DM["datasetmaker.py<br/>チャンク分割・画像/表抽出"]
        PRE[("*_preprocessed.jsonl")]
        PDF --> DI --> DM
        PDF -.PyMuPDF直接.-> DM
        DM --> PRE
    end

    subgraph P2["Phase 2: データ拡張"]
        DICT[("data/dict/terms.json")]
        GRAPH[("data/graph/graph.json")]

        subgraph NoLLM["辞書ベース (LLM不要)"]
            EDICT["expand_dictionary"]
            EELAB["expand_elaboration"]
            EGEN["expand_generalized"]
            EKEY["expand_keywords"]
        end

        subgraph LLM["LLM使用"]
            EQA["expand_qa_difficult"]
            EEN["expand_to_english"]
            EGR["expand_graph_relations"]
        end

        AUG[("*_dictionary / *_elaboration /<br/>*_generalized / *_keywords /<br/>*_qa_difficult / *_en /<br/>graph_relations .jsonl")]

        PRE --> NoLLM
        PRE --> LLM
        DICT --> NoLLM
        DICT --> EQA
        GRAPH --> EGR
        NoLLM --> AUG
        LLM --> AUG
    end

    subgraph P3["Phase 3: 統合・整形"]
        CLEAN["clean_text.py<br/>正規化・重複除去"]
        PACK["pack_sequences.py<br/>シーケンスパッキング"]
        OUT[("train.jsonl")]
        AUG --> CLEAN --> PACK --> OUT
    end
```

## セットアップ

### 環境変数（`.env`）

```
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_MODEL=gpt-4o
AZURE_DI_ENDPOINT=https://your-di-endpoint.cognitiveservices.azure.com
AZURE_DI_API_KEY=your-di-api-key

# オプション: preprocessing_optimizer（--use-optimizer 使用時）
PREPROCESSING_OPTIMIZER_PATH=/path/to/preprocessing_optimizer
```

### 依存パッケージ

```powershell
pip install -r requirements.txt
```

## 使い方

### 1. バッチパイプライン（推奨: `scripts/batch_pipeline.py`）

PDFフォルダを一括処理して最終的な`train.jsonl`を生成します。

```powershell
# 抽出のみ
python scripts/batch_pipeline.py data/input/ -o data/output/train.jsonl

# データ拡張あり
python scripts/batch_pipeline.py data/input/ -o data/output/train.jsonl --augment

# フル装備（Azure DI + 拡張 + パッキング）
python scripts/batch_pipeline.py data/input/ -o data/output/train.jsonl `
    --use-azure-di --augment --pack --max-seq-len 2048

# チェックポイントから再開
python scripts/batch_pipeline.py data/input/ -o data/output/train.jsonl --resume
```

**主なオプション**:

| オプション | 説明 |
|-----------|------|
| `--chunk-size` / `--chunk-overlap` | チャンク分割設定（デフォルト: 1500 / 100） |
| `--use-azure-di` | Azure Document Intelligence使用 |
| `--use-optimizer` | [preprocessing_optimizer](../../RAG/preprocessing_optimizer) でページタイプ判定付き抽出（Azure DI非使用時の精度向上） |
| `--save-markdown` | Azure DI処理後のMarkdownを保存 |
| `--extract-figures` | 図をVision APIでテキスト化 |
| `--convert-tables` | HTML形式の表をLLMでテキスト化 |
| `--augment` | データ拡張を一括有効化 |
| `--aug-paraphrase` / `--aug-qa` / `--aug-summary` / `--aug-keywords` | 個別LLM拡張 |
| `--aug-translation-en` / `--aug-translation-zh` / `--aug-discussion` | 翻訳・議論拡張 |
| `--aug-dictionary` / `--aug-generalized` | 辞書ベース拡張（LLM不要） |
| `--aug-graph` | ナレッジグラフ関係性テキスト化 |
| `--dict-file` / `--graph-file` | 辞書・グラフのパス |
| `--pack` / `--max-seq-len` | シーケンスパッキング |
| `--clean-level` | `off` / `basic` / `aggressive` |
| `--no-toc-removal` | 目次除去を無効化 |
| `--no-shuffle` | 最終マージ時にシャッフルしない |
| `--keep-intermediate` | 中間ファイルを保持 |
| `--tokenizer` | トークナイザ名（例: `llm-jp/llm-jp-3-13b`） |
| `--resume` | チェックポイントから再開 |

### 2. ステップ指定パイプライン（`scripts/pipeline.py`）

```powershell
# 抽出＋辞書ベース拡張
python scripts/pipeline.py data/input/sample.pdf -o output.jsonl `
    --steps extract,dictionary,elaboration

# フル実行
python scripts/pipeline.py data/input/sample.pdf --steps all --use-azure-di

# 既存JSONLに拡張を追加
python scripts/pipeline.py --input existing.jsonl --steps qa,english
```

**ステップ**: `extract` / `dictionary` / `elaboration` / `generalized` / `keywords` / `qa` / `english`

### 3. 個別スクリプト

**辞書ベース（LLM不要）**:
```powershell
python scripts/augment/expand_dictionary.py
python scripts/augment/expand_elaboration.py
python scripts/augment/expand_generalized.py
python scripts/augment/expand_keywords.py
```

**LLM使用**:
```powershell
python scripts/augment/expand_qa_difficult.py
python scripts/augment/expand_to_english.py
python scripts/augment/expand_graph_relations.py
```

### 4. Streamlit UI

```powershell
# JSONLビューアー
streamlit run tools/jsonl_viewer.py

# パイプライン実行UI
streamlit run tools/pipeline_app.py
```

### 5. SoG の処理用イメージ（学習コンソールから使用）

学習コンソール（llm-trainer）の SoG の画面は、処理用イメージ `cpt-pipeline-augment:dev` のコンテナで `scripts/augment/sog_pipeline.py` を実行します。学習コンソールはこのイメージをビルドしません。イメージがない場合や依存パッケージの版を変更した場合は、リポジトリの直下で次のコマンドを実行してビルドします（Dockerfile は `docker/Dockerfile.augment`、ビルドコンテキストは `docker/`）。

```bash
docker build -f docker/Dockerfile.augment -t cpt-pipeline-augment:dev docker/
```

Python の依存パッケージの版は `docker/requirements-augment.lock` で固定しています（取得方法と既知の不整合はファイルの先頭に記載）。版を変更する場合は、このファイルを更新してからビルドします。

## データフォーマット

### 専門用語辞書（`data/dict/terms.json`）

```json
{
  "terms": [
    {
      "headword": "ガス軸受",
      "brief_definition": "空気で回転軸を支持する技術",
      "definition": "詳細な説明...",
      "synonyms": ["ガス潤滑軸受", "ガスベアリング"],
      "domain": "機械工学",
      "confidence": 1.0
    }
  ]
}
```

### ナレッジグラフ（`data/graph/graph.json`）

```json
{
  "graph": {
    "directed": true,
    "multigraph": true,
    "nodes": [{"id": "ガス軸受"}, {"id": "電動ターボ機械"}],
    "edges": [
      {"type": "APPLIES_TO", "source": "ガス軸受", "target": "電動ターボ機械", "key": 0},
      {"type": "IS_A", "source": "ガス軸受", "target": "軸受", "key": 0}
    ]
  }
}
```

**エッジタイプ**: `RELATED_TO` / `APPLIES_TO` / `IS_A` / `AFFECTS` / `HAS_ATTRIBUTE` / `PART_OF` / `BELONGS_TO_CATEGORY`

### 出力JSONL形式

```jsonl
{"text": "...", "augmentation_type": "dictionary"}
{"text": "...", "augmentation_type": "elaboration", "elaborations": [...]}
{"text": "...", "augmentation_type": "generalized", "replacements": [...]}
{"text": "...", "augmentation_type": "keywords", "keywords": [...]}
{"text": "...", "augmentation_type": "qa_difficult", "question": "...", "answer": "..."}
{"text": "...", "augmentation_type": "graph_relations", "node": "...", "relation_count": 5}
```
