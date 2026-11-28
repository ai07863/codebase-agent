import re
from code_parser.ast_parser import CodeNode, parse_repo
from code_parser.relationship import find_callers_for_node
from analysis.pr_diff import ChangedFile, PRDiff


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _norm(path: str) -> str:
    return (path or "").replace("\\", "/").lstrip("./")


def _extract_changed_lines(files: list[ChangedFile]) -> dict[str, set[int]]:
    changed_lines: dict[str, set[int]] = {}
    for f in files:
        lines: set[int] = set()
        new_line_no = 0
        for line in f.patch.split("\n"):
            m = _HUNK_RE.match(line)
            if m:
                new_line_no = int(m.group(1))
                continue
            if line.startswith("+++") or line.startswith("---"):
                continue
            if line.startswith("+"):
                lines.add(new_line_no)
                new_line_no += 1
            elif line.startswith("-"):
                if new_line_no:
                    lines.add(new_line_no)
            elif line.startswith(" "):
                new_line_no += 1
        if lines:
            changed_lines[_norm(f.path)] = lines
    return changed_lines


def _find_changed_nodes(files: list[ChangedFile], nodes: list[CodeNode]) -> list[CodeNode]:
    changed_lines = _extract_changed_lines(files)
    if not changed_lines:
        return []

    changed: list[CodeNode] = []
    for node in nodes:
        if node.type in ("doc", "module"):
            continue
        file_lines = changed_lines.get(_norm(node.file_path))
        if file_lines:
            func_lines = set(range(node.start_line, node.end_line + 1))
            if func_lines & file_lines:
                changed.append(node)
    return changed


def _find_changed_functions(files: list[ChangedFile], nodes: list[CodeNode]) -> list[str]:
    return list(dict.fromkeys(n.name for n in _find_changed_nodes(files, nodes)))


def _find_deleted_nodes(files: list[ChangedFile], head_nodes: list[CodeNode],
                        base_nodes: list[CodeNode]) -> list[CodeNode]:
    touched_files = {_norm(f.path) for f in files}
    head_keys = {(_norm(n.file_path), n.name) for n in head_nodes if n.type not in ("doc", "module")}
    deleted: list[CodeNode] = []
    for bn in base_nodes:
        if bn.type in ("doc", "module"):
            continue
        norm_path = _norm(bn.file_path)
        if norm_path in touched_files and (norm_path, bn.name) not in head_keys:
            deleted.append(bn)
    return deleted


def _calculate_risk(changed_functions: list[str], impacted: dict) -> str:
    if not changed_functions:
        return "none"

    total_callers = sum(len(v) for v in impacted.values())
    if total_callers > 15 or len(changed_functions) > 8:
        return "high"
    elif total_callers > 3 or len(changed_functions) > 2:
        return "medium"
    return "low"


def analyze_impact(diff: PRDiff, repo_path: str, base_repo_path: str | None = None) -> dict:
    nodes = parse_repo(repo_path)
    changed_nodes = _find_changed_nodes(diff.files, nodes)

    deleted_nodes: list[CodeNode] = []
    if base_repo_path:
        try:
            base_nodes = parse_repo(base_repo_path)
            deleted_nodes = _find_deleted_nodes(diff.files, nodes, base_nodes)
        except Exception:
            deleted_nodes = []

    all_changed_nodes = changed_nodes + deleted_nodes
    changed_functions = list(dict.fromkeys(n.name for n in all_changed_nodes))

    impacted: dict[str, list[str]] = {}
    for target in all_changed_nodes:
        caller_nodes = find_callers_for_node(nodes, target)
        caller_labels = [
            f"{c.name} ({c.file_path})" if c.file_path != target.file_path else c.name
            for c in caller_nodes
        ]
        existing = impacted.setdefault(target.name, [])
        for label in caller_labels:
            if label not in existing:
                existing.append(label)

    changed_by_file: dict[str, list[str]] = {}
    for n in all_changed_nodes:
        lst = changed_by_file.setdefault(_norm(n.file_path), [])
        if n.name not in lst:
            lst.append(n.name)

    file_breakdown = []
    for f in diff.files:
        norm_p = _norm(f.path)
        file_funcs = [n for n in nodes if _norm(n.file_path) == norm_p and n.type not in ("doc", "module")]
        affected_funcs = changed_by_file.get(norm_p, [])
        file_breakdown.append({
            "file": f.path,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "affected_functions": affected_funcs,
            "total_functions_in_file": len(file_funcs),
        })

    return {
        "total_files": len(diff.files),
        "total_additions": sum(f.additions for f in diff.files),
        "total_deletions": sum(f.deletions for f in diff.files),
        "changed_functions": changed_functions,
        "deleted_functions": [n.name for n in deleted_nodes],
        "impacted_callers": impacted,
        "file_breakdown": file_breakdown,
        "risk_score": _calculate_risk(changed_functions, impacted),
    }