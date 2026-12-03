import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path
import tree_sitter_python as tspython
from tree_sitter import Language, Parser


@dataclass
class CodeNode:
    node_id: str
    type: str
    name: str
    file_path: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    calls: list[str] = field(default_factory=list)
    body: str = ""
    parent_class: str = ""
    imports: list[str] = field(default_factory=list)


_PARSER_CACHE = {}


def _get_parser(language: str):
    if language in _PARSER_CACHE:
        return _PARSER_CACHE[language]
    parser = None
    try:
        if language == "python":
            parser = Parser(Language(tspython.language()))
        elif language == "go":
            import tree_sitter_go as tsgo
            parser = Parser(Language(tsgo.language()))
        elif language == "javascript":
            import tree_sitter_javascript as tsjs
            parser = Parser(Language(tsjs.language()))
        elif language == "typescript":
            import tree_sitter_typescript as tsts
            lang_fn = getattr(tsts, "language_typescript", None) or getattr(tsts, "language", None)
            if lang_fn is not None:
                parser = Parser(Language(lang_fn()))
        elif language == "java":
            import tree_sitter_java as tsjava
            parser = Parser(Language(tsjava.language()))
        elif language == "rust":
            import tree_sitter_rust as tsrust
            parser = Parser(Language(tsrust.language()))
        elif language == "c":
            import tree_sitter_c as tsc
            parser = Parser(Language(tsc.language()))
        elif language == "cpp":
            import tree_sitter_cpp as tscpp
            parser = Parser(Language(tscpp.language()))
    except Exception:
        parser = None
    _PARSER_CACHE[language] = parser
    return parser


def _detect_language(file_path: str) -> str | None:
    ext = Path(file_path).suffix.lower()
    mapping = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".go": "go",
        ".java": "java",
        ".rs": "rust",
        ".c": "c",
        ".h": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".hpp": "cpp",
    }
    return mapping.get(ext)


# Per-language tree-sitter node types.
_LANG_CONFIG = {
    "python": {
        "function": {"function_definition"},
        "method": set(),
        "class": {"class_definition"},
        "call": {"call"},
        "body_field": "body",
    },
    "go": {
        "function": {"function_declaration"},
        "method": {"method_declaration"},
        "class": {"type_declaration"},
        "call": {"call_expression"},
        "body_field": "body",
    },
    "javascript": {
        "function": {"function_declaration"},
        "method": {"method_definition"},
        "class": {"class_declaration"},
        "call": {"call_expression"},
        "body_field": "body",
    },
    "typescript": {
        "function": {"function_declaration"},
        "method": {"method_definition"},
        "class": {"class_declaration", "interface_declaration"},
        "call": {"call_expression"},
        "body_field": "body",
    },
    "java": {
        "function": set(),
        "method": {"method_declaration", "constructor_declaration"},
        "class": {"class_declaration", "interface_declaration"},
        "call": {"method_invocation"},
        "body_field": "body",
    },
    "rust": {
        "function": {"function_item"},
        "method": set(),
        "class": {"struct_item", "enum_item", "trait_item", "impl_item"},
        "call": {"call_expression"},
        "body_field": "body",
    },
    "c": {
        "function": {"function_definition"},
        "method": set(),
        "class": {"struct_specifier"},
        "call": {"call_expression"},
        "body_field": "body",
    },
    "cpp": {
        "function": {"function_definition"},
        "method": set(),
        "class": {"class_specifier", "struct_specifier"},
        "call": {"call_expression"},
        "body_field": "body",
    },
}


_SOURCE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp"}
_IGNORED_DIRS = {
    "node_modules", "venv", ".venv", "env", "dist", "build", "target",
    "__pycache__", "site-packages", ".tox", ".mypy_cache", ".pytest_cache", "vendor",
}
_MAX_FILE_BYTES = 1_000_000


def _matches_exclude(rel_posix: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return False
    parts = rel_posix.split("/")
    for pat in patterns:
        p = pat.strip().replace("\\", "/")
        if not p:
            continue
        if fnmatch.fnmatch(rel_posix, p) or any(fnmatch.fnmatch(seg, p) for seg in parts):
            return True
    return False


def _resolve_scan_root(root: Path, subdir: str = "") -> Path:
    base = root.resolve()
    sub = (subdir or "").strip().replace("\\", "/").strip("/")
    if not sub:
        return base
    target = (base / sub).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"subdir escapes repository root: {subdir}")
    if not target.is_dir():
        raise ValueError(f"subdir does not exist: {subdir}")
    return target


def _iter_source_files(root: Path, max_bytes: int = _MAX_FILE_BYTES,
                       subdir: str = "", exclude_patterns: list[str] | None = None,
                       languages: list[str] | None = None) -> list[Path]:
    base = root.resolve()
    scan_root = _resolve_scan_root(base, subdir)
    allowed_langs = {l.strip().lower() for l in (languages or []) if l.strip()} or None
    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(scan_root):
        kept_dirs = []
        for d in sorted(dirnames):
            if d.startswith(".") or d in _IGNORED_DIRS:
                continue
            rel_dir = (Path(dirpath) / d).relative_to(base).as_posix()
            if _matches_exclude(rel_dir, exclude_patterns):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() not in _SOURCE_EXTENSIONS:
                continue
            rel_posix = path.relative_to(base).as_posix()
            if _matches_exclude(rel_posix, exclude_patterns):
                continue
            if allowed_langs is not None:
                lang = _detect_language(str(path))
                if lang not in allowed_langs:
                    continue
            try:
                if path.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            results.append(path)
    return results


def _extract_docstring(node, source_bytes: bytes) -> str:
    body = node.child_by_field_name("body")
    if body is None or body.child_count == 0:
        return ""
    first = body.child(0)
    if first.type == "expression_statement" and first.child(0) and first.child(0).type == "string":
        return source_bytes[first.start_byte:first.end_byte].decode("utf-8").strip("\"'")
    return ""


def _go_doc(node, source_bytes: bytes) -> str:
    parts = []
    sibling = node.prev_sibling
    while sibling is not None and sibling.type == "comment":
        parts.append(source_bytes[sibling.start_byte:sibling.end_byte].decode("utf-8"))
        sibling = sibling.prev_sibling
    parts.reverse()
    cleaned = []
    for part in parts:
        line = part.strip()
        if line.startswith("//"):
            line = line[2:]
        elif line.startswith("/*"):
            line = line[2:]
        if line.endswith("*/"):
            line = line[:-2]
        cleaned.append(line.strip())
    return "\n".join(c for c in cleaned if c).strip()


def _extract_doc(node, source_bytes: bytes, lang: str) -> str:
    if lang == "python":
        return _extract_docstring(node, source_bytes)
    return _go_doc(node, source_bytes)


def _normalize_call_name(name: str) -> str:
    name = name.strip()
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    return name


def _extract_calls(node, source_bytes: bytes, call_types: set,
                   stop_types: set | None = None, _is_root: bool = True) -> list[str]:
    if not _is_root and stop_types and node.type in stop_types:
        return []
    calls = []
    if node.type in call_types:
        func_node = node.child(0)
        if func_node:
            raw = source_bytes[func_node.start_byte:func_node.end_byte].decode("utf-8", errors="ignore")
            calls.append(_normalize_call_name(raw))
    for child in node.children:
        calls.extend(_extract_calls(child, source_bytes, call_types, stop_types=stop_types, _is_root=False))
    return calls


def _decl_name(node, source_bytes: bytes, lang: str) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is None and node.type == "type_declaration":
        for child in node.children:
            if child.type == "type_spec":
                name_node = child.child_by_field_name("name")
                break
    if name_node is None:
        return None
    return source_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8")


def _extract_imports(root_node, source_bytes: bytes, lang: str) -> list[str]:
    imports: list[str] = []
    for child in root_node.children:
        if lang == "python" and child.type in ("import_statement", "import_from_statement"):
            text = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore").strip()
            imports.append(text)
        elif lang == "go" and child.type == "import_declaration":
            text = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore").strip()
            imports.append(text)
        elif lang in ("javascript", "typescript") and child.type == "import_statement":
            text = source_bytes[child.start_byte:child.end_byte].decode("utf-8", errors="ignore").strip()
            imports.append(text)
    return imports


def _traverse(node, source_bytes: bytes, file_path: str, lang: str,
              inside_class: str = "", file_imports: list[str] | None = None,
              outer_node=None) -> list[CodeNode]:
    cfg = _LANG_CONFIG[lang]
    nodes = []
    node_type_raw = node.type

    # Preserve Python decorators (@app.get(...), @cli.command(), etc.) on definitions.
    if lang == "python" and node_type_raw == "decorated_definition":
        definition = node.child_by_field_name("definition")
        if definition is not None:
            return _traverse(
                definition, source_bytes, file_path, lang,
                inside_class=inside_class, file_imports=file_imports, outer_node=node,
            )

    if node_type_raw in cfg["function"] or node_type_raw in cfg["method"] or node_type_raw in cfg["class"]:
        name = _decl_name(node, source_bytes, lang)
        if name:
            span = outer_node if outer_node is not None else node
            start_line = span.start_point[0] + 1
            end_line = span.end_point[0] + 1
            body = source_bytes[span.start_byte:span.end_byte].decode("utf-8", errors="ignore")
            raw_sig_lines = [line.strip() for line in body.splitlines() if line.strip()]
            if outer_node is not None:
                # Include decorator lines + def/class signature line
                sig_parts = []
                for ln in raw_sig_lines:
                    sig_parts.append(ln)
                    if not ln.startswith("@"):
                        break
                sig = " ".join(sig_parts)
            else:
                sig = raw_sig_lines[0] if raw_sig_lines else ""
            docstring = _extract_doc(span if outer_node is not None and lang != "python" else node, source_bytes, lang)
            if node_type_raw in cfg["class"]:
                node_type = "class"
                # Keep class declaration calls only; method calls belong to each method node.
                method_stop = cfg["function"] | cfg["method"] | cfg["class"] | {"decorated_definition"}
                calls = _extract_calls(node, source_bytes, cfg["call"], stop_types=method_stop)
            elif node_type_raw in cfg["method"]:
                node_type = "method"
                calls = _extract_calls(node, source_bytes, cfg["call"])
            else:
                node_type = "method" if (lang == "python" and inside_class) else "function"
                calls = _extract_calls(node, source_bytes, cfg["call"])
            node_id = f"{file_path}:{name}:{start_line}"
            nodes.append(CodeNode(
                node_id=node_id,
                type=node_type,
                name=name,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                signature=sig,
                docstring=docstring,
                calls=list(set(calls)),
                body=body,
                parent_class=inside_class if node_type == "method" else "",
                imports=list(file_imports) if file_imports else [],
            ))
            if node_type_raw in cfg["class"]:
                class_body = node.child_by_field_name(cfg["body_field"])
                if class_body:
                    for child in class_body.children:
                        nodes.extend(_traverse(
                            child, source_bytes, file_path, lang,
                            inside_class=name, file_imports=file_imports,
                        ))
    else:
        for child in node.children:
            nodes.extend(_traverse(
                child, source_bytes, file_path, lang,
                inside_class=inside_class, file_imports=file_imports,
            ))
    return nodes


_README_CANDIDATES = ("README.md", "readme.md", "README.rst")
_README_MAX_BYTES = 200_000


def _find_readme_file(root: Path) -> Path | None:
    for candidate in _README_CANDIDATES:
        path = root / candidate
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > _README_MAX_BYTES:
                continue
        except OSError:
            continue
        return path
    return None


def _readme_nodes(root: Path) -> list[CodeNode]:
    path = _find_readme_file(root)
    if path is None:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return []
    if not text:
        return []
    lines = text.splitlines()
    rel = path.relative_to(root).as_posix()
    return [CodeNode(
        node_id=f"{rel}:README:1",
        type="doc",
        name=path.stem,
        file_path=rel,
        start_line=1,
        end_line=len(lines),
        signature=lines[0][:120] if lines else rel,
        docstring="\n".join(lines[:10])[:600],
        calls=[],
        body=text[:8000],
    )]


def parse_single_file(file_path: Path, root: Path) -> tuple[list[CodeNode], str | None]:
    """Parse one source file into CodeNodes; returns (nodes, error_or_none)."""
    lang = _detect_language(str(file_path))
    if not lang or lang not in _LANG_CONFIG:
        return [], None
    parser = _get_parser(lang)
    if parser is None:
        return [], f"parser_unavailable:{lang}"
    try:
        source_bytes = file_path.read_bytes()
        tree = parser.parse(source_bytes)
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"

    rel_path = file_path.resolve().relative_to(root.resolve()).as_posix()
    cfg = _LANG_CONFIG[lang]
    file_imports = _extract_imports(tree.root_node, source_bytes, lang)
    file_nodes = _traverse(tree.root_node, source_bytes, rel_path, lang, file_imports=file_imports)
    out = list(file_nodes)

    decl_stop = cfg["function"] | cfg["method"] | cfg["class"] | {"decorated_definition"}
    top_calls = list(set(_extract_calls(tree.root_node, source_bytes, cfg["call"], stop_types=decl_stop)))
    if not file_nodes or top_calls:
        text = source_bytes.decode("utf-8", errors="ignore").strip()
        if text:
            lines = text.splitlines()
            out.append(CodeNode(
                node_id=f"{rel_path}:<module>:1",
                type="module",
                name=file_path.stem if not file_nodes else f"{file_path.stem}.<module>",
                file_path=rel_path,
                start_line=1,
                end_line=len(lines),
                signature=f"# module {rel_path}",
                docstring="",
                calls=top_calls,
                body=text[:4000],
                imports=file_imports,
            ))
    return out, None


def parse_repo(repo_path: str, subdir: str = "",
               exclude_patterns: list[str] | None = None,
               languages: list[str] | None = None) -> list[CodeNode]:
    nodes: list[CodeNode] = []
    root = Path(repo_path).resolve()
    for file_path in _iter_source_files(
        root, subdir=subdir, exclude_patterns=exclude_patterns, languages=languages
    ):
        file_nodes, _err = parse_single_file(file_path, root)
        nodes.extend(file_nodes)
    scan_root = _resolve_scan_root(root, subdir)
    readme_nodes = _readme_nodes(scan_root)
    if scan_root != root and readme_nodes:
        # Adjust relative file_path to be relative to repo root
        for rn in readme_nodes:
            rel = (scan_root / rn.file_path).relative_to(root).as_posix()
            rn.file_path = rel
            rn.node_id = f"{rel}:README:1"
    nodes.extend(readme_nodes)
    return nodes