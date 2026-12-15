"""
ナレッジグラフの関係性情報をテキスト化するデータ拡張スクリプト
graph.jsonからノードごとの関係をLLMで自然な日本語文に変換
"""

import json
import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import networkx as nx

# プロンプト定義のインポート
sys.path.insert(0, str(Path(__file__).parent.parent))
from prompts import get_system_prompt, get_user_prompt
from llm_factory import create_pydanticai_agent

# .envファイルを読み込み（スクリプト位置基準の絶対パス）
PROJECT_ROOT = Path(__file__).parent.parent.parent
load_dotenv(PROJECT_ROOT / '.env')


# 出力スキーマの定義
class RelationText(BaseModel):
    """関係性テキストのスキーマ"""
    text: str = Field(description="関係性を説明する自然な日本語文")


# Agent の遅延初期化
_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        _agent = create_pydanticai_agent(
            output_type=RelationText,
            system_prompt=get_system_prompt("graph_relations"),
        )
    return _agent


def is_valid_node(node_id: str) -> bool:
    """
    有効なノードIDかどうかを判定
    64文字の16進数ハッシュはドキュメント参照なので除外
    """
    # 64文字の16進数パターンにマッチするか
    if re.match(r'^[0-9a-f]{64}$', node_id):
        return False
    return True


def load_graph(graph_file: str) -> dict:
    """
    graph.jsonを読み込み

    Returns:
        dict: グラフデータ（nodes, edges）
    """
    with open(graph_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return data.get("graph", {})


def build_node_relations(graph: dict) -> dict:
    """
    ノードごとに関係をグループ化

    Returns:
        dict: {
            "ガス軸受": {
                "RELATED_TO": ["軸支持", "油潤滑軸受"],
                "APPLIES_TO": ["電動ターボ機械", "輸送機器"],
                ...
            },
            ...
        }
    """
    node_relations = {}
    edges = graph.get("edges", [])

    # 重複排除用のセット
    seen_edges = set()

    for edge in edges:
        rel_type = edge.get("type", "")
        source = edge.get("source", "")
        target = edge.get("target", "")

        # MENTIONSは除外（ドキュメント参照）
        if rel_type == "MENTIONS":
            continue

        # ハッシュIDのノードは除外
        if not is_valid_node(source) or not is_valid_node(target):
            continue

        # 重複チェック（同じsource-type-targetは1回のみ）
        edge_key = (source, rel_type, target)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        # ノードの関係を格納
        if source not in node_relations:
            node_relations[source] = {}

        if rel_type not in node_relations[source]:
            node_relations[source][rel_type] = []

        node_relations[source][rel_type].append(target)

    return node_relations


def format_relations_for_prompt(node: str, relations: dict) -> str:
    """
    ノードの関係情報をプロンプト用にフォーマット
    """
    lines = []
    for rel_type, targets in relations.items():
        targets_str = ", ".join(targets)
        lines.append(f"- {rel_type}: {targets_str}")

    return "\n".join(lines)


def load_networkx_graph(graph_file: str) -> nx.MultiDiGraph:
    """
    graph.jsonをNetworkX MultiDiGraphとして読み込み
    ハッシュノードとMENTIONSエッジは除外
    """
    with open(graph_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    G = nx.node_link_graph(data["graph"], multigraph=True, edges="edges")

    # ハッシュノードを除去
    remove_nodes = [n for n in G.nodes() if not is_valid_node(str(n))]
    G.remove_nodes_from(remove_nodes)

    # MENTIONSエッジを除去
    remove_edges = [
        (u, v, k)
        for u, v, k, d in G.edges(keys=True, data=True)
        if d.get("type") == "MENTIONS"
    ]
    G.remove_edges_from(remove_edges)

    return G


def extract_paths(G: nx.MultiDiGraph, cutoff: int = 3) -> list[dict]:
    """
    全ノードペア間のsimple pathsを抽出

    Args:
        G: NetworkX MultiDiGraph
        cutoff: パスの最大ホップ数

    Returns:
        list of {"nodes": [n1, n2, ...], "triples": [{"src": n1, "rel": R, "tgt": n2}, ...]}
    """
    UG = G.to_undirected()
    nodes = list(G.nodes())
    all_paths = []
    seen = set()

    for i, src in enumerate(nodes):
        for tgt in nodes[i + 1:]:
            for path in nx.all_simple_paths(UG, src, tgt, cutoff=cutoff):
                if len(path) < 3:
                    continue
                path_key = tuple(path)
                if path_key in seen:
                    continue
                seen.add(path_key)

                triples = []
                for k in range(len(path) - 1):
                    u, v = path[k], path[k + 1]
                    edge_data = G.get_edge_data(u, v) or G.get_edge_data(v, u)
                    if edge_data:
                        first_edge = next(iter(edge_data.values()))
                        rel = first_edge.get("type", "RELATED_TO")
                    else:
                        rel = "RELATED_TO"
                    triples.append({"src": u, "rel": rel, "tgt": v})

                all_paths.append({"nodes": list(path), "triples": triples})

    return all_paths


def format_path_for_prompt(path_data: dict) -> str:
    """
    パスをプロンプト用テキストにフォーマット

    Output: "ガス軸受 →(IS_A)→ ラジアル軸受 →(APPLIES_TO)→ 電動ターボ機械"
    """
    parts = [path_data["triples"][0]["src"]]
    for t in path_data["triples"]:
        parts.append(f"→({t['rel']})→")
        parts.append(t["tgt"])
    return " ".join(parts)


# パス用 Agent の遅延初期化
_path_agent = None


def _get_path_agent():
    global _path_agent
    if _path_agent is None:
        _path_agent = create_pydanticai_agent(
            output_type=RelationText,
            system_prompt=get_system_prompt("graph_path"),
        )
    return _path_agent


async def generate_path_text(path_data: dict, max_chars: int = 150) -> str:
    """
    パスをLLMでテキスト化
    """
    path_formatted = format_path_for_prompt(path_data)
    prompt = get_user_prompt(
        "graph_path",
        path_formatted=path_formatted,
        max_chars=max_chars,
    )

    try:
        agent = _get_path_agent()
        result = await asyncio.wait_for(agent.run(prompt), timeout=60)
        return result.output.text
    except asyncio.TimeoutError:
        print(f"パステキスト生成タイムアウト ({path_formatted[:50]}...)")
        return ""
    except Exception as e:
        print(f"パステキスト生成エラー: {e}")
        return ""


async def generate_relation_text(node: str, relations: dict, max_chars: int = 100) -> str:
    """
    ノードの関係情報をLLMでテキスト化
    """
    relations_formatted = format_relations_for_prompt(node, relations)
    prompt = get_user_prompt(
        "graph_relations",
        node=node,
        relations_formatted=relations_formatted,
        max_chars=max_chars
    )

    try:
        agent = _get_agent()
        result = await asyncio.wait_for(agent.run(prompt), timeout=60)
        return result.output.text
    except asyncio.TimeoutError:
        print(f"テキスト生成タイムアウト ({node})")
        return ""
    except Exception as e:
        print(f"テキスト生成エラー ({node}): {e}")
        return ""


async def process(
    graph_file: str,
    max_chars: int = 100,
    batch_size: int = 5,
    include_paths: bool = True,
    path_cutoff: int = 3,
) -> list:
    """
    パイプライン用: グラフファイルから関係テキストを生成して返す

    Args:
        graph_file: グラフJSONファイルのパス
        max_chars: 生成テキストの目標文字数
        batch_size: 並行処理のバッチサイズ
        include_paths: パスベーステキスト生成を含めるか
        path_cutoff: パスの最大ホップ数

    Returns:
        list: [{"text": str, "source": "graph_relations"|"graph_path", ...}, ...]
    """
    graph = load_graph(graph_file)
    node_relations = build_node_relations(graph)

    results = []
    nodes = list(node_relations.keys())

    # 既存: ノード単位のテキスト生成
    for i in range(0, len(nodes), batch_size):
        batch_nodes = nodes[i:i + batch_size]

        tasks = [
            generate_relation_text(node, node_relations[node], max_chars)
            for node in batch_nodes
        ]
        batch_results = await asyncio.gather(*tasks)

        for node, text in zip(batch_nodes, batch_results):
            if text:
                relation_count = sum(len(targets) for targets in node_relations[node].values())
                results.append({
                    "text": text,
                    "source": "graph_relations",
                    "node": node,
                    "relation_count": relation_count
                })

        print(f"ノード進捗: {min(i + batch_size, len(nodes))}/{len(nodes)}件処理完了")

    # 新規: パスベースのテキスト生成
    if include_paths:
        G = load_networkx_graph(graph_file)
        paths = extract_paths(G, cutoff=path_cutoff)
        print(f"パス数: {len(paths)}件（cutoff={path_cutoff}）")

        for i in range(0, len(paths), batch_size):
            batch = paths[i:i + batch_size]
            tasks = [generate_path_text(p, max_chars=150) for p in batch]
            batch_results = await asyncio.gather(*tasks)

            for path_data, text in zip(batch, batch_results):
                if text:
                    results.append({
                        "text": text,
                        "source": "graph_path",
                        "path": format_path_for_prompt(path_data),
                        "hop_count": len(path_data["triples"]),
                    })

            print(f"パス進捗: {min(i + batch_size, len(paths))}/{len(paths)}件処理完了")

    return results


async def process_graph_file(
    graph_file: str,
    output_file: str,
    max_chars: int = 100,
    batch_size: int = 5,
    max_nodes: Optional[int] = None,
    include_paths: bool = True,
    path_cutoff: int = 3,
    max_paths: Optional[int] = None,
):
    """
    グラフファイルを読み込み、関係テキストを生成して出力

    Args:
        graph_file: 入力グラフJSONファイルのパス
        output_file: 出力JSONLファイルのパス
        max_chars: 生成テキストの目標文字数
        batch_size: 並行処理のバッチサイズ
        max_nodes: 処理する最大ノード数（テスト用、Noneで全ノード処理）
        include_paths: パスベーステキスト生成を含めるか
        path_cutoff: パスの最大ホップ数
        max_paths: 処理する最大パス数（テスト用、Noneで全パス処理）
    """
    graph_path = Path(graph_file)
    output_path = Path(output_file)

    if not graph_path.exists():
        raise FileNotFoundError(f"グラフファイルが見つかりません: {graph_file}")

    # グラフを読み込み
    print(f"グラフ読み込み: {graph_file}")
    graph = load_graph(graph_file)
    node_relations = build_node_relations(graph)

    total_nodes = len(node_relations)
    total_edges = sum(len(targets) for rels in node_relations.values() for targets in rels.values())
    print(f"有効ノード数: {total_nodes}")
    print(f"有効エッジ数: {total_edges}")

    print(f"処理開始")
    print(f"出力先: {output_file}")
    print(f"目標文字数: {max_chars}文字")

    processed_count = 0
    nodes = list(node_relations.keys())

    if max_nodes:
        nodes = nodes[:max_nodes]

    with open(output_path, 'w', encoding='utf-8') as f_out:
        # ノード単位のテキスト生成
        for i in range(0, len(nodes), batch_size):
            batch_nodes = nodes[i:i + batch_size]

            tasks = [
                generate_relation_text(node, node_relations[node], max_chars)
                for node in batch_nodes
            ]
            batch_results = await asyncio.gather(*tasks)

            for node, text in zip(batch_nodes, batch_results):
                if text:
                    relation_count = sum(len(targets) for targets in node_relations[node].values())
                    output_data = {
                        "text": text,
                        "augmentation_type": "graph_relations",
                        "node": node,
                        "relation_count": relation_count,
                        "relations": node_relations[node]
                    }
                    f_out.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                    processed_count += 1

            print(f"ノード進捗: {min(i + batch_size, len(nodes))}/{len(nodes)}件処理完了")

        # パスベースのテキスト生成
        if include_paths:
            G = load_networkx_graph(graph_file)
            paths = extract_paths(G, cutoff=path_cutoff)
            print(f"パス数: {len(paths)}件（cutoff={path_cutoff}）")

            if max_paths:
                paths = paths[:max_paths]

            for i in range(0, len(paths), batch_size):
                batch = paths[i:i + batch_size]
                tasks = [generate_path_text(p, max_chars=150) for p in batch]
                batch_results = await asyncio.gather(*tasks)

                for path_data, text in zip(batch, batch_results):
                    if text:
                        output_data = {
                            "text": text,
                            "augmentation_type": "graph_path",
                            "path": format_path_for_prompt(path_data),
                            "hop_count": len(path_data["triples"]),
                        }
                        f_out.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                        processed_count += 1

                print(f"パス進捗: {min(i + batch_size, len(paths))}/{len(paths)}件処理完了")

    print(f"処理完了: 合計{processed_count}件のテキストを生成")


async def main():
    """メイン処理"""
    import argparse
    parser = argparse.ArgumentParser(
        description="ナレッジグラフからテキストを生成",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--graph", default="data/graph/graph.json", help="入力グラフJSONファイル")
    parser.add_argument("-o", "--output", default="data/output/graph_relations.jsonl", help="出力JSONLファイル")
    parser.add_argument("--max-chars", type=int, default=100, help="ノード単位テキストの目標文字数")
    parser.add_argument("--batch-size", type=int, default=5, help="並行処理のバッチサイズ")
    parser.add_argument("--max-nodes", type=int, default=None, help="処理する最大ノード数（テスト用）")
    parser.add_argument("--path-cutoff", type=int, default=3, help="パスの最大ホップ数")
    parser.add_argument("--max-paths", type=int, default=None, help="処理する最大パス数（テスト用）")
    parser.add_argument("--no-paths", action="store_true", help="パス生成をスキップ（ノード単位のみ）")

    args = parser.parse_args()

    await process_graph_file(
        graph_file=args.graph,
        output_file=args.output,
        max_chars=args.max_chars,
        batch_size=args.batch_size,
        max_nodes=args.max_nodes,
        include_paths=not args.no_paths,
        path_cutoff=args.path_cutoff,
        max_paths=args.max_paths,
    )


if __name__ == "__main__":
    asyncio.run(main())
