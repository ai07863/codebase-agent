from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from code_parser.ast_parser import CodeNode


_AMBIGUOUS_GENERIC_NAMES = {
    "__init__", "__str__", "__repr__", "__call__", "__len__", "__iter__",
    "get", "set", "run", "close", "open", "read", "write", "update", "delete",
    "add", "remove", "pop", "clear", "copy", "items", "keys", "values", "format",
    "start", "stop", "init", "reset", "validate", "parse", "render", "handle",
    "String", "Error", "Close", "Read", "Write", "ServeHTTP",
}


def _module_tokens(file_path: str) -> set[str]:
    p = Path(file_path.replace("\\", "/"))
    tokens = {p.stem.lower()}
    if p.parent.name and p.parent.name != ".":
        tokens.add(p.parent.name.lower())
    dotted = p.with_suffix("").as_posix().replace("/", ".").lower()
    tokens.add(dotted)
    return {t for t in tokens if t and t != "__init__"}


def _import_matches(caller: CodeNode, target: CodeNode) -> bool:
    imports = getattr(caller, "imports", None) or []
    if not imports:
        return False
    joined = "\n".join(imports).lower()
    if target.name.lower() in joined:
        return True
    parent_cls = (getattr(target, "parent_class", "") or "").lower()
    if parent_cls and parent_cls in joined:
        return True
    return any(tok in joined for tok in _module_tokens(target.file_path))


def resolve_call_targets(caller: CodeNode, call_name: str,
                         by_name: dict[str, list[CodeNode]],
                         strict: bool = True) -> list[CodeNode]:
    """Resolve a call site to candidate CodeNodes using same-file and import hints."""
    candidates = [c for c in by_name.get(call_name, []) if c.node_id != caller.node_id]
    if not candidates:
        return []
    if len(candidates) == 1:
        return candidates

    same_file = [c for c in candidates if c.file_path == caller.file_path]
    if same_file:
        return same_file

    imported = [c for c in candidates if _import_matches(caller, c)]
    if imported:
        return imported

    if strict and call_name in _AMBIGUOUS_GENERIC_NAMES:
        return []
    return candidates


@dataclass
class CallIndex:
    """Precomputed forward & reverse call graph for O(1) caller lookups and fast deleted-symbol checks."""
    by_id: dict[str, CodeNode] = field(default_factory=dict)
    by_name: dict[str, list[CodeNode]] = field(default_factory=dict)
    forward: dict[str, list[str]] = field(default_factory=dict)
    reverse: dict[str, list[CodeNode]] = field(default_factory=dict)
    nodes_calling_name: dict[str, list[CodeNode]] = field(default_factory=dict)

    def find_callers(self, target: CodeNode) -> list[CodeNode]:
        if target.node_id in self.by_id:
            return list(self.reverse.get(target.node_id, []))
        # Deleted/external symbol: inspect only nodes whose call list mentions target.name.
        candidates = self.nodes_calling_name.get(target.name)
        if not candidates:
            return []
        augmented_list = list(self.by_name.get(target.name, []))
        if all(n.node_id != target.node_id for n in augmented_list):
            augmented_list.append(target)
        local_by_name = {target.name: augmented_list}
        callers: list[CodeNode] = []
        for node in candidates:
            if node.node_id == target.node_id:
                continue
            resolved = resolve_call_targets(node, target.name, local_by_name, strict=True)
            if any(r.node_id == target.node_id for r in resolved):
                callers.append(node)
        return callers

    def find_callers_by_name(self, symbol: str) -> list[CodeNode]:
        targets = self.by_name.get(symbol, [])
        if not targets:
            return list(self.nodes_calling_name.get(symbol, []))
        seen: set[str] = set()
        out: list[CodeNode] = []
        for t in targets:
            for c in self.reverse.get(t.node_id, []):
                if c.node_id not in seen:
                    seen.add(c.node_id)
                    out.append(c)
        return out


def build_call_index(nodes: list[CodeNode]) -> CallIndex:
    """Build forward, reverse, and call-name inverted indexes in a single pass."""
    by_id: dict[str, CodeNode] = {}
    by_name: dict[str, list[CodeNode]] = defaultdict(list)
    nodes_calling_name: dict[str, list[CodeNode]] = defaultdict(list)
    for n in nodes:
        by_id[n.node_id] = n
        by_name[n.name].append(n)
        for call in set(n.calls):
            nodes_calling_name[call].append(n)

    forward: dict[str, list[str]] = {}
    reverse: dict[str, list[CodeNode]] = defaultdict(list)
    reverse_seen: dict[str, set[str]] = defaultdict(set)

    for node in nodes:
        callees = forward.setdefault(node.node_id, [])
        callees_seen: set[str] = set(callees)
        for call in node.calls:
            for target in resolve_call_targets(node, call, by_name, strict=True):
                if target.node_id == node.node_id:
                    continue
                if target.node_id not in callees_seen:
                    callees_seen.add(target.node_id)
                    callees.append(target.node_id)
                if node.node_id not in reverse_seen[target.node_id]:
                    reverse_seen[target.node_id].add(node.node_id)
                    reverse[target.node_id].append(node)

    return CallIndex(
        by_id=by_id,
        by_name=dict(by_name),
        forward=forward,
        reverse=dict(reverse),
        nodes_calling_name=dict(nodes_calling_name),
    )


def find_callers_for_node(nodes: list[CodeNode], target: CodeNode,
                          call_index: CallIndex | None = None) -> list[CodeNode]:
    """Find nodes that call a specific target node after scope/import disambiguation."""
    if call_index is not None:
        return call_index.find_callers(target)
    return build_call_index(nodes).find_callers(target)


def build_project_map(nodes: list[CodeNode], max_files: int = 60) -> str:
    counts = Counter(node.file_path for node in nodes)
    files = sorted(counts)
    lines = [f"{path} ({counts[path]})" for path in files[:max_files]]
    if len(files) > max_files:
        lines.append(f"... (+{len(files) - max_files} more files)")
    return "\n".join(lines)


def build_call_graph(nodes: list[CodeNode]) -> dict[str, list[str]]:
    """Build a call graph keyed by unique node_id to avoid merging same-named functions across files."""
    return build_call_index(nodes).forward


def find_callers(nodes: list[CodeNode], target_name: str) -> list[str]:
    return [n.name for n in nodes if target_name in n.calls]


def _display_label(node: CodeNode, name_counts: Counter) -> str:
    parent = getattr(node, "parent_class", "") or ""
    base = f"{parent}.{node.name}" if parent else node.name
    if name_counts[node.name] > 1 and node.file_path:
        short_file = Path(node.file_path.replace("\\", "/")).name
        return f"{base} ({short_file})"
    return base


def file_level_edges(nodes: list[CodeNode]) -> list[dict]:
    by_name: dict[str, list[CodeNode]] = defaultdict(list)
    for n in nodes:
        by_name[n.name].append(n)
    counts: Counter = Counter()
    for node in nodes:
        for call in node.calls:
            targets = resolve_call_targets(node, call, by_name, strict=True)
            target_files = {t.file_path for t in targets if t.file_path and t.file_path != node.file_path}
            for tf in target_files:
                counts[(node.file_path, tf)] += 1
    return [{"source": s, "target": t, "count": c} for (s, t), c in sorted(counts.items())]


def _short_desc(node: CodeNode) -> str:
    text = (node.docstring or "").strip()
    if text:
        first = text.splitlines()[0].strip()
        return first[:120]
    return (node.signature or "").strip()[:120]


def graph_data(nodes: list[CodeNode], max_nodes: int = 400, max_edges: int = 800,
               call_graph: dict[str, list[str]] | None = None) -> dict:
    graph = call_graph if call_graph is not None else build_call_graph(nodes)
    node_by_id: dict[str, CodeNode] = {n.node_id: n for n in nodes}
    name_counts = Counter(n.name for n in nodes)

    in_deg: Counter = Counter()
    out_deg: Counter = Counter()
    edges: list[tuple[str, str]] = []
    for caller_id, callee_ids in graph.items():
        for callee_id in callee_ids:
            if caller_id == callee_id:
                continue
            edges.append((caller_id, callee_id))
            in_deg[callee_id] += 1
            out_deg[caller_id] += 1

    truncated = len(edges) > max_edges
    edges = edges[:max_edges]
    used: set[str] = set()
    for source, target in edges:
        used.add(source)
        used.add(target)
    node_ids = sorted(used, key=lambda nid: (-(in_deg[nid] + out_deg[nid]), nid))
    if len(node_ids) > max_nodes:
        node_ids = node_ids[:max_nodes]
        truncated = True
    allowed = set(node_ids)
    edges = [(s, t) for s, t in edges if s in allowed and t in allowed]

    out_nodes = []
    for nid in node_ids:
        node = node_by_id.get(nid)
        out_nodes.append({
            "id": nid,
            "name": node.name if node else nid,
            "label": _display_label(node, name_counts) if node else nid,
            "file": node.file_path if node else "",
            "line": node.start_line if node else 1,
            "desc": _short_desc(node) if node else "",
            "in": in_deg[nid],
            "out": out_deg[nid],
        })

    return {
        "nodes": out_nodes,
        "edges": [{"source": s, "target": t} for s, t in edges],
        "truncated": truncated,
    }


def graph_to_mermaid(graph: dict[str, list[str]], max_edges: int = 150) -> str:
    edges = []
    for caller, callees in graph.items():
        for callee in callees:
            if caller == callee:
                continue
            edges.append((caller, callee))
    truncated = len(edges) > max_edges
    edges = edges[:max_edges]
    lines = ["```mermaid", "graph TD"]
    for caller, callee in edges:
        lines.append(f"    {caller}[{caller}] --> {callee}[{callee}]")
    if truncated:
        lines.append(f'    truncated_note["⚠ 关系过多，仅显示前 {max_edges} 条"]')
    lines.append("```")
    return "\n".join(lines)