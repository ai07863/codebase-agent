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
}


_SOURCE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java"}
_IGNORED_DIRS = {
    "node_modules", "venv", ".venv", "env", "dist", "build", "target",
    "__pycache__", "site-packages", ".tox", ".mypy_cache", ".pytest_cache", "vendor",
}
_MAX_FILE_BYTES = 1_000_000


def _iter_source_files(root: Path, max_bytes: int = _MAX_FILE_BYTES) -> list[Path]:
    results: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _IGNORED_DIRS
        )
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix not in _SOURCE_EXTENSIONS:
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


def _extract_calls(node, source_bytes: bytes, call_types: set) -> list[str]:
    calls = []
    if node.type in call_types:
        func_node = node.child(0)
        if func_node:
            raw = source_bytes[func_node.start_byte:func_node.end_byte].decode("utf-8")
            calls.append(_normalize_call_name(raw))
    for child in node.children:
        calls.extend(_extract_calls(child, source_bytes, call_types))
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
            elif node_type_raw in cfg["method"]:
                node_type = "method"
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


def _readme_nodes(root: Path) -> list[CodeNode]:
    nodes: list[CodeNode] = []
    for candidate in ("README.md", "readme.md", "README.rst"):
        path = root / candidate
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > 200_000:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not text:
            continue
        lines = text.splitlines()
        rel = path.relative_to(root).as_posix()
        nodes.append(CodeNode(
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
        ))
        break
    return nodes


def parse_repo(repo_path: str) -> list[CodeNode]:
    nodes = []
    root = Path(repo_path)
    for file_path in _iter_source_files(root):
        lang = _detect_language(str(file_path))
        if not lang or lang not in _LANG_CONFIG:
            continue
        parser = _get_parser(lang)
        if parser is None:
            continue
        try:
            source_bytes = file_path.read_bytes()
            tree = parser.parse(source_bytes)
        except OSError:
            continue
        rel_path = file_path.relative_to(root).as_posix()
        file_imports = _extract_imports(tree.root_node, source_bytes, lang)
        file_nodes = _traverse(tree.root_node, source_bytes, rel_path, lang, file_imports=file_imports)
        if file_nodes:
            nodes.extend(file_nodes)
        else:
            # Fallback module-level node for files with top-level config/routing/entrypoint code.
            text = source_bytes.decode("utf-8", errors="ignore").strip()
            if text:
                lines = text.splitlines()
                nodes.append(CodeNode(
                    node_id=f"{rel_path}:<module>:1",
                    type="module",
                    name=file_path.stem,
                    file_path=rel_path,
                    start_line=1,
                    end_line=len(lines),
                    signature=f"# module {rel_path}",
                    docstring="",
                    calls=list(set(_extract_calls(tree.root_node, source_bytes, _LANG_CONFIG[lang]["call"]))),
                    body=text[:4000],
                    imports=file_imports,
                ))
    nodes.extend(_readme_nodes(root))
    return nodes