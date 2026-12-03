"""Offline retrieval smoke benchmark used by CI."""

import argparse
import json
import subprocess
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


def _read_snapshot_lines(repo_root: Path, file_path: str, git_ref: str | None = None) -> list[str] | None:
    rel = file_path.replace("\\", "/").lstrip("./")
    if git_ref:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{git_ref}:{rel}"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return None
        return out.stdout.splitlines()
    target = (repo_root / rel).resolve()
    try:
        target.relative_to(repo_root.resolve())
    except ValueError:
        return None
    if not target.is_file():
        return None
    try:
        return target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


def _verify_citation(result, node_map: dict[str, CodeNode],
                     repo_root: Path | None = None,
                     git_ref: str | None = None,
                     file_cache: dict[str, list[str] | None] | None = None) -> bool:
    src = node_map.get(result.node_id)
    if not src or src.file_path != result.file_path or not (1 <= result.start_line <= result.end_line):
        return False
    if repo_root is None:
        return True
    cache = file_cache if file_cache is not None else {}
    if result.file_path not in cache:
        cache[result.file_path] = _read_snapshot_lines(repo_root, result.file_path, git_ref=git_ref)
    lines = cache[result.file_path]
    if not lines or result.end_line > len(lines):
        return False
    snippet = "\n".join(lines[result.start_line - 1 : result.end_line]).strip()
    if not snippet:
        return False
    if src.type not in ("doc", "module") and src.name and src.name not in snippet:
        return False
    return True


def evaluate(raw_nodes: list[dict], cases: list[dict], k: int = 3,
             repo_root: str | Path | None = None,
             git_ref: str | None = None) -> dict:
    nodes = _nodes(raw_nodes)
    node_map = {n.node_id: n for n in nodes}
    ast_index = ASTIndex(nodes)
    vec = _NullVectorStore()
    root_path = Path(repo_root).resolve() if repo_root is not None else None
    file_cache: dict[str, list[str] | None] = {}

    hits = 0
    valid_citations = 0
    total_citations = 0
    cases_with_valid_citation = 0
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
        case_valid = 0
        for result in ranked:
            total_citations += 1
            if _verify_citation(result, node_map, repo_root=root_path, git_ref=git_ref, file_cache=file_cache):
                valid_citations += 1
                case_valid += 1
        if case_valid > 0:
            cases_with_valid_citation += 1
        details.append({
            "question": question,
            "expected": expected,
            "route": route,
            "hit": hit,
            "valid_citations": case_valid,
            "total_citations": len(ranked),
            "retrieved": [result.file_path for result in ranked],
        })
    total = len(cases)
    accuracy = valid_citations / total_citations if total_citations > 0 else 0.0
    coverage = cases_with_valid_citation / total if total > 0 else 0.0
    return {
        "k": k,
        "total": total,
        "hits": hits,
        "top_k_hit_rate": hits / total if total else 0.0,
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "citation_coverage_rate": coverage,
        "citation_accuracy_rate": accuracy,
        "citation_validity_rate": accuracy,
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
