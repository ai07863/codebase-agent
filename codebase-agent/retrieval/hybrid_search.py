from dataclasses import replace
from retrieval.vector_store import VectorStore
from retrieval.ast_index import ASTIndex
from embedding.embedder import Embedder


_RRF_K = 60


def _reciprocal_rank_fusion(rank_lists: list[list]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for results in rank_lists:
        for rank, result in enumerate(results):
            scores[result.node_id] = scores.get(result.node_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
    return scores


def diversify(results: list, k: int, per_file: int = 3) -> list:
    counts: dict[str, int] = {}
    picked = []
    for result in results:
        count = counts.get(result.file_path, 0)
        if count >= per_file:
            continue
        counts[result.file_path] = count + 1
        picked.append(result)
        if len(picked) >= k:
            break
    return picked


def hybrid_search(
    query: str,
    vector_store: VectorStore,
    ast_index: ASTIndex,
    embedder: Embedder,
    k: int = 5,
) -> list:
    pool_k = max(k * 2, 10)
    ast_hits = ast_index.search_by_name(query)[:pool_k]
    vec_hits = vector_store.search(query, embedder, pool_k) if vector_store is not None else []
    bm25_hits = ast_index.bm25.search(query, pool_k)
    rank_lists = [ast_hits, vec_hits, bm25_hits]

    representatives: dict[str, object] = {}
    for results in rank_lists:
        for result in results:
            representatives.setdefault(result.node_id, result)

    fused = _reciprocal_rank_fusion(rank_lists)
    # Give exact AST symbol matches a small boost so direct name lookups win ties.
    for hit in ast_hits:
        if getattr(hit, "score", 0.0) >= 3.0 and hit.node_id in fused:
            fused[hit.node_id] += 1.0 / (_RRF_K + 1)

    ordered = sorted(fused, key=lambda node_id: fused[node_id], reverse=True)
    return [replace(representatives[node_id], score=fused[node_id]) for node_id in ordered[:k]]


def _serialize_hits(hits: list, is_distance: bool = False) -> list[dict]:
    out = []
    for h in hits:
        item = {
            "node_id": h.node_id,
            "name": h.name,
            "file_path": h.file_path,
            "start_line": h.start_line,
            "end_line": h.end_line,
            "score": round(float(h.score), 4),
        }
        if is_distance:
            item["similarity"] = round(max(0.0, 1.0 - float(h.score)), 4)
        out.append(item)
    return out


def hybrid_search_debug(
    query: str,
    vector_store: VectorStore,
    ast_index: ASTIndex,
    embedder: Embedder,
    k: int = 5,
) -> dict:
    """Return per-channel hits (AST / Vector / BM25) alongside final RRF fusion scores."""
    pool_k = max(k * 2, 10)
    ast_hits = ast_index.search_by_name(query)[:pool_k]
    vec_hits = vector_store.search(query, embedder, pool_k) if vector_store is not None else []
    bm25_hits = ast_index.bm25.search(query, pool_k)
    rank_lists = [ast_hits, vec_hits, bm25_hits]

    representatives: dict[str, object] = {}
    for results in rank_lists:
        for result in results:
            representatives.setdefault(result.node_id, result)

    fused = _reciprocal_rank_fusion(rank_lists)
    for hit in ast_hits:
        if getattr(hit, "score", 0.0) >= 3.0 and hit.node_id in fused:
            fused[hit.node_id] += 1.0 / (_RRF_K + 1)

    ordered = sorted(fused, key=lambda node_id: fused[node_id], reverse=True)
    fused_hits = [replace(representatives[node_id], score=fused[node_id]) for node_id in ordered[:k]]
    return {
        "ast": _serialize_hits(ast_hits[:k]),
        "vector": _serialize_hits(vec_hits[:k], is_distance=True),
        "bm25": _serialize_hits(bm25_hits[:k]),
        "fused": _serialize_hits(fused_hits),
    }