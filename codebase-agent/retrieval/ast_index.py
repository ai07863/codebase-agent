import re
from collections import defaultdict
from code_parser.ast_parser import CodeNode
from code_parser.relationship import CallIndex, build_call_index
from retrieval.vector_store import SearchResult
from retrieval.bm25_index import BM25Index


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_STOP_WORDS = {
    "where", "is", "are", "the", "a", "an", "defined", "function", "class",
    "method", "definition", "location", "of", "how", "does", "do", "work",
    "works", "what", "which", "in", "to", "for", "find", "show", "me", "this",
    "that", "and", "or", "used", "use", "from", "with", "about", "by", "on",
    "how", "can", "why", "when", "who",
}


def _query_candidates(query: str) -> list[str]:
    q = (query or "").strip()
    if not q:
        return []
    candidates: list[str] = []
    # 1. Exact backticked symbols get priority
    for quoted in re.findall(r"`([^`]+)`", q):
        tok = quoted.strip()
        if tok and tok not in candidates:
            candidates.append(tok)
    # 2. Whole query if it looks like a bare symbol
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", q) and q not in candidates:
        candidates.append(q)
    # 3. Identifier tokens from natural language queries
    for tok in _IDENT_RE.findall(q):
        low = tok.lower()
        if low in _STOP_WORDS or len(tok) < 2:
            continue
        if tok not in candidates:
            candidates.append(tok)
        if "." in tok:
            tail = tok.rsplit(".", 1)[-1]
            if len(tail) >= 2 and tail.lower() not in _STOP_WORDS and tail not in candidates:
                candidates.append(tail)
    return candidates


class ASTIndex:
    def __init__(self, nodes: list[CodeNode], call_index: CallIndex | None = None):
        self.nodes: list[CodeNode] = list(nodes)
        self.by_name: dict[str, list[CodeNode]] = defaultdict(list)
        self.by_file: dict[str, list[CodeNode]] = defaultdict(list)
        for node in nodes:
            self.by_name[node.name].append(node)
            self.by_file[node.file_path].append(node)
        self.bm25 = BM25Index(self.nodes)
        self._call_index: CallIndex | None = call_index

    @property
    def call_index(self) -> CallIndex:
        if self._call_index is None:
            self._call_index = build_call_index(self.nodes)
        return self._call_index

    def lookup(self, name: str) -> list[CodeNode]:
        return self.by_name.get(name, [])

    def lookup_one(self, name: str) -> CodeNode | None:
        results = self.by_name.get(name, [])
        return results[0] if results else None

    def search_by_name(self, query: str) -> list[SearchResult]:
        candidates = _query_candidates(query)
        if not candidates:
            raw = (query or "").strip().lower()
            if not raw:
                return []
            candidates = [raw]

        scored: dict[str, tuple[float, int, CodeNode]] = {}
        for cand in candidates:
            q = cand.lower()
            has_dot = "." in q
            for name, nodes in self.by_name.items():
                lname = name.lower()
                for node in nodes:
                    parent = (getattr(node, "parent_class", "") or "").lower()
                    qualified = f"{parent}.{lname}" if parent else lname
                    match_score = 0.0
                    if has_dot:
                        if qualified == q:
                            match_score = 3.5
                        elif q in qualified:
                            match_score = 2.0
                    if match_score == 0.0:
                        if lname == q:
                            match_score = 3.0
                        elif lname.startswith(q) and len(q) >= 3:
                            match_score = 2.0
                        elif q in lname and len(q) >= 3:
                            match_score = 1.0
                    if match_score > 0.0:
                        prev = scored.get(node.node_id)
                        if prev is None or match_score > prev[0]:
                            scored[node.node_id] = (match_score, len(name), node)

        ordered = sorted(scored.values(), key=lambda item: (-item[0], item[1], item[2].file_path))
        return [
            SearchResult(
                node_id=node.node_id,
                name=node.name,
                file_path=node.file_path,
                start_line=node.start_line,
                end_line=node.end_line,
                score=score,
            )
            for score, _name_len, node in ordered
        ]
