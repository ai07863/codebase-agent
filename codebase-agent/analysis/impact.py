import re
from collections import Counter
from pathlib import Path
from code_parser.ast_parser import CodeNode, parse_repo, _detect_language, _LANG_CONFIG
from code_parser.relationship import build_call_index
from analysis.pr_diff import ChangedFile, PRDiff


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_SENSITIVE_FILENAMES = {
    "dockerfile", "makefile", "pyproject.toml", "requirements.txt", "requirements-dev.txt",
    "package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "go.mod", "go.sum",
    "cargo.toml", "pom.xml", "build.gradle", ".env", ".env.example",
}
_SENSITIVE_EXTS = {".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".conf", ".sql", ".sh", ".cmd", ".ps1", ".tf"}
_SENSITIVE_PATH_PARTS = (".github/workflows/", "migrations/", "k8s/", "helm/", "deploy/", "infra/", "terraform/", "scripts/")
_HIGH_RISK_CONFIG_RE = re.compile(
    r"(?i)(replicas|secret|password|token|auth|permission|privileged|allow_origins|drop\s+table|truncate\s+table|rm\s+-rf|chmod\s+777)"
)


def _norm(path: str) -> str:
    return (path or "").replace("\\", "/").lstrip("./")


def _is_sensitive_file(path: str) -> bool:
    norm = _norm(path).lower()
    name = Path(norm).name
    if name in _SENSITIVE_FILENAMES or name.startswith("docker-compose") or name.startswith("dockerfile"):
        return True
    if any(part in norm for part in _SENSITIVE_PATH_PARTS):
        return True
    return Path(norm).suffix in _SENSITIVE_EXTS


def _has_high_risk_config_change(f: ChangedFile) -> bool:
    for line in (f.patch or "").splitlines():
        if (line.startswith("+") or line.startswith("-")) and not line.startswith(("+++", "---")):
            if _HIGH_RISK_CONFIG_RE.search(line):
                return True
    return False


def _is_parsable_source(path: str) -> bool:
    lang = _detect_language(path)
    return bool(lang and lang in _LANG_CONFIG)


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


def _qualified_name(node: CodeNode) -> str:
    parent = (getattr(node, "parent_class", "") or "").strip()
    return f"{parent}.{node.name}" if parent else node.name


def _symbol_identity(node: CodeNode) -> tuple[str, str]:
    return (_norm(node.file_path), _qualified_name(node))


def _find_deleted_nodes(files: list[ChangedFile], head_nodes: list[CodeNode],
                        base_nodes: list[CodeNode]) -> list[CodeNode]:
    touched_files = {_norm(f.path) for f in files}
    rename_map: dict[str, str] = {}
    for f in files:
        prev = getattr(f, "previous_path", None)
        if prev:
            norm_prev = _norm(prev)
            touched_files.add(norm_prev)
            rename_map[norm_prev] = _norm(f.path)

    head_keys = {_symbol_identity(n) for n in head_nodes if n.type not in ("doc", "module")}
    deleted: list[CodeNode] = []
    seen: set[tuple[str, str]] = set()
    for bn in base_nodes:
        if bn.type in ("doc", "module"):
            continue
        ident = _symbol_identity(bn)
        if ident[0] not in touched_files:
            continue
        # For renamed files, check whether the symbol still exists at the new path.
        target_path = rename_map.get(ident[0], ident[0])
        if (target_path, ident[1]) not in head_keys and ident not in seen:
            seen.add(ident)
            deleted.append(bn)
    return deleted


def _calculate_risk(changed_functions: list[str], impacted: dict,
                    files: list[ChangedFile] | None = None,
                    sensitive_files: list[str] | None = None,
                    unparsed_files: list[str] | None = None,
                    high_risk_config: bool = False) -> tuple[str, list[str]]:
    files = files or []
    sensitive_files = sensitive_files or []
    unparsed_files = unparsed_files or []
    reasons: list[str] = []

    if not files and not changed_functions:
        return "none", reasons

    total_callers = sum(len(v) for v in impacted.values())
    total_add = sum(f.additions for f in files)
    total_del = sum(f.deletions for f in files)
    deleted_files = [f.path for f in files if f.status == "deleted"]

    level = 0  # 0=none/unassessed, 1=low, 2=medium, 3=high
    if changed_functions:
        if total_callers > 15 or len(changed_functions) > 8:
            level = max(level, 3)
            reasons.append(f"涉及 {len(changed_functions)} 个函数及 {total_callers} 处下游调用")
        elif total_callers > 3 or len(changed_functions) > 2:
            level = max(level, 2)
            reasons.append(f"涉及 {len(changed_functions)} 个函数及 {total_callers} 处下游调用")
        else:
            level = max(level, 1)

    if sensitive_files:
        if high_risk_config:
            level = max(level, 3)
            reasons.append(f"敏感配置/部署文件包含关键项变更（{', '.join(sensitive_files[:3])}）")
        else:
            level = max(level, 2)
            reasons.append(f"包含配置/CI/依赖/脚本变更（{', '.join(sensitive_files[:3])}）")

    if deleted_files and (total_del >= 20 or total_del > total_add * 2):
        level = max(level, 2)
        reasons.append(f"包含文件删除或高比例代码删除（-{total_del} 行）")

    if level == 0:
        if unparsed_files or files:
            reasons.append("变更文件未包含可静态解析的函数定义，静态影响分析未能充分覆盖")
            return "unassessed", reasons
        return "none", reasons

    score_map = {1: "low", 2: "medium", 3: "high"}
    return score_map[level], reasons


def analyze_impact(diff: PRDiff, repo_path: str, base_repo_path: str | None = None,
                   analysis_warnings: list[str] | None = None) -> dict:
    warnings = list(analysis_warnings or [])
    nodes = parse_repo(repo_path)
    changed_nodes = _find_changed_nodes(diff.files, nodes)

    deleted_nodes: list[CodeNode] = []
    if base_repo_path:
        try:
            base_nodes = parse_repo(base_repo_path)
            deleted_nodes = _find_deleted_nodes(diff.files, nodes, base_nodes)
        except Exception as exc:
            deleted_nodes = []
            warnings.append(f"解析 base 提交失败，已跳过删除函数静态对比：{exc}")

    # Deduplicate by (file_path, qualified_name) so same-named symbols across files stay distinct.
    dedup_changed: list[tuple[CodeNode, bool]] = []
    seen_ident: set[tuple[str, str]] = set()
    for n in changed_nodes:
        ident = _symbol_identity(n)
        if ident not in seen_ident:
            seen_ident.add(ident)
            dedup_changed.append((n, False))
    for n in deleted_nodes:
        ident = _symbol_identity(n)
        if ident not in seen_ident:
            seen_ident.add(ident)
            dedup_changed.append((n, True))

    short_name_counts = Counter(n.name for n, _ in dedup_changed)
    qual_counts = Counter(_qualified_name(n) for n, _ in dedup_changed)

    def _display_key(node: CodeNode) -> str:
        qual = _qualified_name(node)
        norm_p = _norm(node.file_path)
        if short_name_counts[node.name] > 1 or qual_counts[qual] > 1:
            return f"{qual} ({norm_p})"
        return qual

    call_index = build_call_index(nodes)

    changed_functions: list[str] = []
    deleted_functions: list[str] = []
    changed_symbols: list[dict] = []
    impacted: dict[str, list[str]] = {}
    changed_by_file: dict[str, list[str]] = {}

    for target, is_deleted in dedup_changed:
        key = _display_key(target)
        qual = _qualified_name(target)
        norm_p = _norm(target.file_path)
        changed_functions.append(key)
        if is_deleted:
            deleted_functions.append(key)
        changed_symbols.append({
            "node_id": target.node_id,
            "file_path": norm_p,
            "name": target.name,
            "qualified_name": qual,
            "display_name": key,
            "deleted": is_deleted,
        })

        caller_nodes = call_index.find_callers(target)
        caller_labels: list[str] = []
        seen_labels: set[str] = set()
        for c in caller_nodes:
            c_qual = _qualified_name(c)
            label = f"{c_qual} ({_norm(c.file_path)})" if _norm(c.file_path) != norm_p else c_qual
            if label not in seen_labels:
                seen_labels.add(label)
                caller_labels.append(label)
        impacted[key] = caller_labels

        lst = changed_by_file.setdefault(norm_p, [])
        if qual not in lst:
            lst.append(qual)

    sensitive_files: list[str] = []
    unparsed_files: list[str] = []
    high_risk_config = False
    file_breakdown = []
    for f in diff.files:
        norm_p = _norm(f.path)
        if _is_sensitive_file(f.path):
            sensitive_files.append(f.path)
            if _has_high_risk_config_change(f):
                high_risk_config = True
        if not _is_parsable_source(f.path):
            unparsed_files.append(f.path)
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

    risk_score, risk_reasons = _calculate_risk(
        changed_functions,
        impacted,
        files=diff.files,
        sensitive_files=sensitive_files,
        unparsed_files=unparsed_files,
        high_risk_config=high_risk_config,
    )

    return {
        "total_files": len(diff.files),
        "total_additions": sum(f.additions for f in diff.files),
        "total_deletions": sum(f.deletions for f in diff.files),
        "changed_functions": changed_functions,
        "changed_symbols": changed_symbols,
        "deleted_functions": deleted_functions,
        "impacted_callers": impacted,
        "file_breakdown": file_breakdown,
        "sensitive_files": sensitive_files,
        "unparsed_files": unparsed_files,
        "analysis_warnings": warnings,
        "risk_reasons": risk_reasons,
        "risk_score": risk_score,
    }