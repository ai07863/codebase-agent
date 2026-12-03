"""Offline retrieval smoke benchmark used by CI."""

import argparse
import json
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from agent.router import classify_query, is_overview_query
from code_parser.ast_parser import CodeNode
from retrieval.ast_index import ASTIndex
from retrieval.hybrid_search import hybrid_search, diversify

try:
    from evaluation.matching import path_matches
except ModuleNotFoundError:  # running as a script: python evaluation/ci_benchmark.py
    from matching import path_matches


class _NullVectorStore:
    def search(self, query: str, embedder, k: int = 5):
        return []


def load_dataset(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _nodes(raw_nodes: list[dict]) -> list[CodeNode]:
    return [CodeNode(**node) for node in raw_nodes]


def evaluate(raw_nodes: list[dict], cases: list[dict], k: int = 3) -> dict:
    nodes = _nodes(raw_nodes)
    node_map = {n.node_id: n for n in nodes}
    ast_index = ASTIndex(nodes)
    vec = _NullVectorStore()
    hits = 0
    valid_citations = 0
    total_citations = 0
    details = []
    for case in cases:
        question = case["question"]
        expected = case["source_file"]
        route = classify_query(question)
        overview = is_overview_query(question)
        if route == "exact":
            ranked = ast_index.search_by_name(question)[:k]
            if not ranked:
                ranked = hybrid_search(question, vec, ast_index, None, k=k)
        elif overview:
            ranked = diversify(hybrid_search(question, vec, ast_index, None, k=k * 3), k)
        else:
            ranked = hybrid_search(question, vec, ast_index, None, k=k)
        hit = any(path_matches(expected, result.file_path) for result in ranked)
        hits += 1 if hit else 0
        for result in ranked:
            total_citations += 1
            src = node_map.get(result.node_id)
            if src and src.file_path == result.file_path and 1 <= result.start_line <= result.end_line:
                valid_citations += 1
        details.append({
            "question": question,
            "expected": expected,
            "route": route,
            "hit": hit,
            "retrieved": [result.file_path for result in ranked],
        })
    total = len(cases)
    return {
        "k": k,
        "total": total,
        "hits": hits,
        "top_k_hit_rate": hits / total if total else 0.0,
        "citation_validity_rate": valid_citations / total_citations if total_citations else 1.0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline retrieval smoke benchmark")
    parser.add_argument("--data", default=str(Path(__file__).parent / "data" / "ci_smoke.json"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-hit-rate", type=float, default=None)
    args = parser.parse_args()
    dataset = load_dataset(args.data)
    result = evaluate(dataset["nodes"], dataset["cases"], k=args.k)
    print(f"Top-{result['k']} hit rate: {result['top_k_hit_rate']:.2%} ({result['hits']}/{result['total']})")
    if args.min_hit_rate is not None and result["top_k_hit_rate"] < args.min_hit_rate:
        print(f"Below threshold {args.min_hit_rate:.0%}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
