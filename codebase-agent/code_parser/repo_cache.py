import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from code_parser.ast_parser import (
    CodeNode,
    parse_repo,
    parse_single_file,
    _iter_source_files,
    _find_readme_file,
    _readme_nodes,
    _resolve_scan_root,
)


_CACHE_VERSION = 4


def _norm_scope(subdir: str = "", exclude_patterns: list[str] | None = None,
                languages: list[str] | None = None) -> dict:
    return {
        "subdir": (subdir or "").strip().replace("\\", "/").strip("/"),
        "exclude_patterns": sorted({p.strip() for p in (exclude_patterns or []) if p.strip()}),
        "languages": sorted({l.strip().lower() for l in (languages or []) if l.strip()}),
    }


def _git_head_sha(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return ""


def _collect_tracked_files(root: Path, scope: dict) -> tuple[list[Path], Path | None]:
    base = root.resolve()
    source_files = _iter_source_files(
        base,
        subdir=scope["subdir"],
        exclude_patterns=scope["exclude_patterns"],
        languages=scope["languages"],
    )
    scan_root = _resolve_scan_root(base, scope["subdir"])
    readme = _find_readme_file(scan_root)
    return source_files, readme


def source_fingerprint(root: str | Path, subdir: str = "",
                       exclude_patterns: list[str] | None = None,
                       languages: list[str] | None = None) -> str:
    base = Path(root).resolve()
    scope = _norm_scope(subdir, exclude_patterns, languages)
    digest = hashlib.sha256()
    digest.update(f"v{_CACHE_VERSION}|{json.dumps(scope, sort_keys=True)}\0".encode("utf-8"))
    source_files, readme = _collect_tracked_files(base, scope)
    files = list(source_files)
    if readme is not None:
        files.append(readme)
    for path in files:
        try:
            stat = path.stat()
        except OSError:
            continue
        rel = path.resolve().relative_to(base).as_posix()
        digest.update(f"{rel}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _cache_file(root: Path, cache_dir: str | Path) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"nodes-{key}.json"


def _scope_file(root: Path, cache_dir: str | Path) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"scope-{key}.json"


def save_repo_scope(root: str | Path, cache_dir: str | Path,
                    subdir: str = "", exclude_patterns: list[str] | None = None,
                    languages: list[str] | None = None) -> dict:
    scope = _norm_scope(subdir, exclude_patterns, languages)
    path = _scope_file(Path(root), cache_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scope, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return scope


def load_repo_scope(root: str | Path, cache_dir: str | Path) -> dict:
    path = _scope_file(Path(root), cache_dir)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return _norm_scope(
                raw.get("subdir", ""),
                raw.get("exclude_patterns"),
                raw.get("languages"),
            )
        except (OSError, ValueError, TypeError):
            pass
    return _norm_scope()


def remove_repo_cache(root: str | Path, cache_dir: str | Path) -> None:
    for p in (_cache_file(Path(root), cache_dir), _scope_file(Path(root), cache_dir)):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def read_index_metadata(root: str | Path, cache_dir: str | Path) -> dict:
    """Inspect current cache metadata and freshness against the repository on disk."""
    base = Path(root).resolve()
    scope = load_repo_scope(base, cache_dir)
    cache_path = _cache_file(base, cache_dir)
    current_head = _git_head_sha(base)
    current_fp = source_fingerprint(
        base,
        subdir=scope["subdir"],
        exclude_patterns=scope["exclude_patterns"],
        languages=scope["languages"],
    )
    meta = {
        "cached": False,
        "stale": True,
        "commit_sha": current_head,
        "indexed_commit_sha": "",
        "indexed_at": None,
        "files_total": 0,
        "files_parsed": 0,
        "failed_files": [],
        "nodes_count": 0,
        "reused_files": 0,
        "reparsed_files": 0,
        "scope": scope,
    }
    if not cache_path.exists():
        return meta
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return meta

    stored_meta = data.get("meta") or {}
    version_ok = data.get("version") == _CACHE_VERSION
    fp_ok = data.get("fingerprint") == current_fp
    meta.update({
        "cached": version_ok,
        "stale": not (version_ok and fp_ok),
        "indexed_commit_sha": stored_meta.get("commit_sha", ""),
        "indexed_at": stored_meta.get("indexed_at"),
        "files_total": stored_meta.get("files_total", 0),
        "files_parsed": stored_meta.get("files_parsed", 0),
        "failed_files": stored_meta.get("failed_files", []),
        "nodes_count": len(data.get("nodes", [])),
        "reused_files": stored_meta.get("reused_files", 0),
        "reparsed_files": stored_meta.get("reparsed_files", 0),
    })
    return meta


def parse_repo_cached(root: str | Path, cache_dir: str | Path,
                      parser=parse_repo, subdir: str | None = None,
                      exclude_patterns: list[str] | None = None,
                      languages: list[str] | None = None) -> list[CodeNode]:
    """Incrementally parse only changed/added files, reusing cached AST nodes for unchanged files."""
    base = Path(root).resolve()
    if subdir is None and exclude_patterns is None and languages is None:
        scope = load_repo_scope(base, cache_dir)
    else:
        scope = _norm_scope(subdir or "", exclude_patterns, languages)

    cache_path = _cache_file(base, cache_dir)
    fingerprint = source_fingerprint(
        base,
        subdir=scope["subdir"],
        exclude_patterns=scope["exclude_patterns"],
        languages=scope["languages"],
    )

    prev_data = None
    if cache_path.exists():
        try:
            prev_data = json.loads(cache_path.read_text(encoding="utf-8"))
            if prev_data.get("version") == _CACHE_VERSION and prev_data.get("fingerprint") == fingerprint:
                return [CodeNode(**node) for node in prev_data.get("nodes", [])]
        except (OSError, ValueError, TypeError):
            prev_data = None

    # Custom parser function (e.g. unit test double) falls back to full call
    if parser is not parse_repo:
        nodes = parser(str(base))
        meta = {
            "commit_sha": _git_head_sha(base),
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "files_total": 0,
            "files_parsed": 0,
            "failed_files": [],
            "reused_files": 0,
            "reparsed_files": 0,
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({
                    "version": _CACHE_VERSION,
                    "fingerprint": fingerprint,
                    "scope": scope,
                    "meta": meta,
                    "nodes": [asdict(n) for n in nodes],
                }),
                encoding="utf-8",
            )
        except OSError:
            pass
        return nodes

    prev_files: dict = {}
    if isinstance(prev_data, dict) and prev_data.get("version") == _CACHE_VERSION:
        prev_files = prev_data.get("files") or {}

    source_files, readme = _collect_tracked_files(base, scope)
    new_files_map: dict[str, dict] = {}
    all_nodes: list[CodeNode] = []
    failed_files: list[dict] = []
    reused_count = 0
    reparsed_count = 0

    for file_path in source_files:
        rel = file_path.resolve().relative_to(base).as_posix()
        try:
            st = file_path.stat()
            sig = f"{st.st_size}|{st.st_mtime_ns}"
        except OSError as exc:
            failed_files.append({"path": rel, "error": str(exc)})
            continue

        cached_entry = prev_files.get(rel)
        if cached_entry and cached_entry.get("sig") == sig:
            reused_count += 1
            entry_nodes = [CodeNode(**n) for n in cached_entry.get("nodes", [])]
            all_nodes.extend(entry_nodes)
            if cached_entry.get("error"):
                failed_files.append({"path": rel, "error": cached_entry["error"]})
            new_files_map[rel] = cached_entry
            continue

        reparsed_count += 1
        file_nodes, err = parse_single_file(file_path, base)
        if err:
            failed_files.append({"path": rel, "error": err})
        all_nodes.extend(file_nodes)
        new_files_map[rel] = {
            "sig": sig,
            "error": err,
            "nodes": [asdict(n) for n in file_nodes],
        }

    # Include README from scan root
    if readme is not None:
        scan_root = _resolve_scan_root(base, scope["subdir"])
        readme_nodes = _readme_nodes(scan_root)
        for rn in readme_nodes:
            if scan_root != base:
                rel = (scan_root / rn.file_path).relative_to(base).as_posix()
                rn.file_path = rel
                rn.node_id = f"{rel}:README:1"
        all_nodes.extend(readme_nodes)

    meta = {
        "commit_sha": _git_head_sha(base),
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "files_total": len(source_files),
        "files_parsed": len(source_files) - len(failed_files),
        "failed_files": failed_files[:50],
        "reused_files": reused_count,
        "reparsed_files": reparsed_count,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({
                "version": _CACHE_VERSION,
                "fingerprint": fingerprint,
                "scope": scope,
                "meta": meta,
                "files": new_files_map,
                "nodes": [asdict(n) for n in all_nodes],
            }),
            encoding="utf-8",
        )
    except OSError:
        pass
    return all_nodes
