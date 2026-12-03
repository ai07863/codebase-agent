import hashlib
import json
import os
import subprocess
import uuid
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


_CACHE_VERSION = 6


def _atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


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


def _published_file(root: Path, cache_dir: str | Path) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"published-{key}.json"


def _build_state_file(root: Path, cache_dir: str | Path) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"build-state-{key}.json"


def _branch_file(root: Path, cache_dir: str | Path) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"branch-{key}.json"


def _snapshot_nodes_file(root: Path, cache_dir: str | Path, snapshot_id: str) -> Path:
    key = hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:16]
    safe_snap = "".join(ch for ch in (snapshot_id or "") if ch.isalnum() or ch in ("_", "-"))[:24] or "snap"
    return Path(cache_dir) / f"snap-{key}-{safe_snap}.json"


def save_repo_branch(root: str | Path, cache_dir: str | Path, branch: str, *, strict: bool = False) -> None:
    path = _branch_file(Path(root), cache_dir)
    try:
        _atomic_write_json(path, {"branch": (branch or "").strip()})
    except OSError:
        if strict:
            raise


def load_repo_branch(root: str | Path, cache_dir: str | Path) -> str:
    path = _branch_file(Path(root), cache_dir)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return str(raw.get("branch") or "").strip()
        except (OSError, ValueError, TypeError):
            pass
    return ""


def save_snapshot_nodes(root: str | Path, cache_dir: str | Path, snapshot_id: str,
                        nodes: list[CodeNode]) -> str:
    """Atomically persist immutable AST nodes for a published snapshot; raises on I/O failure."""
    path = _snapshot_nodes_file(Path(root), cache_dir, snapshot_id)
    _atomic_write_json(path, {
        "version": _CACHE_VERSION,
        "snapshot_id": snapshot_id,
        "nodes": [asdict(n) for n in nodes],
    })
    return path.name


def load_snapshot_nodes(root: str | Path, cache_dir: str | Path, snapshot_id: str) -> list[CodeNode] | None:
    if not snapshot_id:
        return None
    path = _snapshot_nodes_file(Path(root), cache_dir, snapshot_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("snapshot_id") != snapshot_id:
            return None
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list):
            return None
        return [CodeNode(**n) for n in raw_nodes]
    except (OSError, ValueError, TypeError):
        return None


def remove_snapshot_nodes(root: str | Path, cache_dir: str | Path, snapshot_id: str) -> None:
    if not snapshot_id:
        return
    path = _snapshot_nodes_file(Path(root), cache_dir, snapshot_id)
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def save_repo_scope(root: str | Path, cache_dir: str | Path,
                    subdir: str = "", exclude_patterns: list[str] | None = None,
                    languages: list[str] | None = None, *, strict: bool = False) -> dict:
    scope = _norm_scope(subdir, exclude_patterns, languages)
    path = _scope_file(Path(root), cache_dir)
    try:
        _atomic_write_json(path, scope)
    except OSError:
        if strict:
            raise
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


def save_published_manifest(root: str | Path, cache_dir: str | Path, manifest: dict) -> None:
    """Persist published snapshot manifest atomically; NEVER swallow write errors."""
    path = _published_file(Path(root), cache_dir)
    _atomic_write_json(path, manifest)
    # Read-back verification ensures the published pointer is recoverable after restart.
    loaded = load_published_manifest(root, cache_dir)
    if not loaded or loaded.get("snapshot_id") != manifest.get("snapshot_id"):
        raise OSError(f"Published manifest read-back verification failed for {path}")


def load_published_manifest(root: str | Path, cache_dir: str | Path) -> dict | None:
    path = _published_file(Path(root), cache_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def save_build_state(root: str | Path, cache_dir: str | Path, state: dict) -> None:
    try:
        _atomic_write_json(_build_state_file(Path(root), cache_dir), state)
    except OSError:
        pass


def load_build_state(root: str | Path, cache_dir: str | Path) -> dict | None:
    path = _build_state_file(Path(root), cache_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def commit_parse_cache(root: str | Path, cache_dir: str | Path, cache_payload: dict,
                       *, strict: bool = False) -> None:
    try:
        _atomic_write_json(_cache_file(Path(root), cache_dir), cache_payload)
    except OSError:
        if strict:
            raise


def remove_repo_cache(root: str | Path, cache_dir: str | Path) -> None:
    base = Path(root)
    key = hashlib.sha256(str(base.resolve()).encode("utf-8")).hexdigest()[:16]
    targets = [
        _cache_file(base, cache_dir),
        _scope_file(base, cache_dir),
        _published_file(base, cache_dir),
        _build_state_file(base, cache_dir),
        _branch_file(base, cache_dir),
    ]
    cdir = Path(cache_dir)
    if cdir.exists():
        targets.extend(cdir.glob(f"snap-{key}-*.json"))
    for p in targets:
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def read_index_metadata(root: str | Path, cache_dir: str | Path) -> dict:
    """Inspect published snapshot status, parse health, freshness and latest build error."""
    base = Path(root).resolve()
    published = load_published_manifest(base, cache_dir)
    build_state = load_build_state(base, cache_dir) or {}
    scope = _norm_scope(
        (published.get("scope") or {}).get("subdir", ""),
        (published.get("scope") or {}).get("exclude_patterns"),
        (published.get("scope") or {}).get("languages"),
    ) if published else load_repo_scope(base, cache_dir)

    cache_path = _cache_file(base, cache_dir)
    current_head = _git_head_sha(base)
    try:
        current_fp = source_fingerprint(
            base,
            subdir=scope["subdir"],
            exclude_patterns=scope["exclude_patterns"],
            languages=scope["languages"],
        )
    except (OSError, ValueError):
        current_fp = ""

    meta = {
        "cached": False,
        "published": bool(published),
        "stale": True,
        "commit_sha": current_head,
        "indexed_commit_sha": "",
        "active_snapshot_id": "",
        "active_commit_sha": "",
        "active_collection": "",
        "indexed_at": None,
        "published_at": None,
        "files_total": 0,
        "files_parsed": 0,
        "failed_files": [],
        "has_parse_errors": False,
        "is_empty_repo": False,
        "parse_status": "unindexed",
        "nodes_count": 0,
        "reused_files": 0,
        "reparsed_files": 0,
        "embedded_chunks": 0,
        "reused_chunks": 0,
        "tracked_branch": load_repo_branch(base, cache_dir),
        "scope": scope,
        "last_build_status": build_state.get("status"),
        "last_build_error": build_state.get("error"),
        "last_build_at": build_state.get("attempted_at"),
        "last_build_commit_sha": build_state.get("commit_sha", ""),
    }

    if published:
        failed_files = published.get("failed_files") or []
        has_parse_errors = bool(published.get("has_parse_errors") or failed_files)
        is_empty_repo = bool(published.get("is_empty_repo"))
        parse_status = published.get("parse_status") or (
            "partial_failure" if has_parse_errors else ("empty_repo" if is_empty_repo else "ok")
        )
        fp_ok = bool(current_fp and published.get("fingerprint") == current_fp)
        last_failed = build_state.get("status") == "failed"
        meta.update({
            "cached": True,
            "published": True,
            "stale": (not fp_ok) or has_parse_errors or last_failed,
            "indexed_commit_sha": published.get("commit_sha", ""),
            "active_snapshot_id": published.get("snapshot_id", ""),
            "active_commit_sha": published.get("commit_sha", ""),
            "active_collection": published.get("collection_name", ""),
            "indexed_at": published.get("published_at") or published.get("indexed_at"),
            "published_at": published.get("published_at"),
            "files_total": published.get("files_total", 0),
            "files_parsed": published.get("files_parsed", 0),
            "failed_files": failed_files,
            "has_parse_errors": has_parse_errors,
            "is_empty_repo": is_empty_repo,
            "parse_status": parse_status,
            "nodes_count": published.get("nodes_count", 0),
            "reused_files": published.get("reused_files", 0),
            "reparsed_files": published.get("reparsed_files", 0),
            "embedded_chunks": published.get("embedded_chunks", 0),
            "reused_chunks": published.get("reused_chunks", 0),
            "tracked_branch": published.get("branch") or load_repo_branch(base, cache_dir),
        })
        return meta

    if not cache_path.exists():
        return meta
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return meta

    stored_meta = data.get("meta") or {}
    version_ok = data.get("version") == _CACHE_VERSION
    fp_ok = bool(current_fp and data.get("fingerprint") == current_fp)
    failed_files = stored_meta.get("failed_files") or []
    has_parse_errors = bool(stored_meta.get("has_parse_errors") or failed_files)
    is_empty_repo = bool(stored_meta.get("is_empty_repo"))
    parse_status = stored_meta.get("parse_status") or (
        "partial_failure" if has_parse_errors else ("empty_repo" if is_empty_repo else "ok")
    )
    meta.update({
        "cached": version_ok,
        "stale": not (version_ok and fp_ok and not has_parse_errors),
        "indexed_commit_sha": stored_meta.get("commit_sha", ""),
        "indexed_at": stored_meta.get("indexed_at"),
        "files_total": stored_meta.get("files_total", 0),
        "files_parsed": stored_meta.get("files_parsed", 0),
        "failed_files": failed_files,
        "has_parse_errors": has_parse_errors,
        "is_empty_repo": is_empty_repo,
        "parse_status": parse_status,
        "nodes_count": len(data.get("nodes", [])),
        "reused_files": stored_meta.get("reused_files", 0),
        "reparsed_files": stored_meta.get("reparsed_files", 0),
    })
    return meta


def parse_repo_with_meta(
    root: str | Path,
    cache_dir: str | Path,
    *,
    subdir: str | None = None,
    exclude_patterns: list[str] | None = None,
    languages: list[str] | None = None,
    commit_cache: bool = True,
    cache_key_root: str | Path | None = None,
) -> tuple[list[CodeNode], dict, dict]:
    """Incrementally parse files, ALWAYS retrying previously failed files.

    When commit_cache=False, does not overwrite on-disk cache until caller commits it.
    cache_key_root lets callers parse a temporary worktree while keying cache to the main repo dir.
    """
    base = Path(root).resolve()
    key_root = Path(cache_key_root).resolve() if cache_key_root is not None else base
    if subdir is None and exclude_patterns is None and languages is None:
        scope = load_repo_scope(key_root, cache_dir)
    else:
        scope = _norm_scope(subdir or "", exclude_patterns, languages)

    cache_path = _cache_file(key_root, cache_dir)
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
        except (OSError, ValueError, TypeError):
            prev_data = None

    # Whole-repo fast path is ONLY valid when previous parse had zero failed files.
    if isinstance(prev_data, dict) and prev_data.get("version") == _CACHE_VERSION:
        prev_meta = prev_data.get("meta") or {}
        prev_failed = prev_meta.get("failed_files") or []
        prev_has_errors = bool(prev_meta.get("has_parse_errors") or prev_failed)
        if prev_data.get("fingerprint") == fingerprint and not prev_has_errors:
            nodes = [CodeNode(**node) for node in prev_data.get("nodes", [])]
            meta = dict(prev_meta)
            meta.setdefault("commit_sha", _git_head_sha(base))
            meta.setdefault("fingerprint", fingerprint)
            meta.setdefault("scope", scope)
            meta.setdefault("has_parse_errors", False)
            meta.setdefault("is_empty_repo", len(nodes) == 0 and meta.get("files_total", 0) == 0)
            meta.setdefault("parse_status", "empty_repo" if meta["is_empty_repo"] else "ok")
            return nodes, meta, prev_data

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
        # Never reuse a previously failed file entry; always retry parsing it.
        if cached_entry and cached_entry.get("sig") == sig and not cached_entry.get("error"):
            reused_count += 1
            entry_nodes = [CodeNode(**n) for n in cached_entry.get("nodes", [])]
            all_nodes.extend(entry_nodes)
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

    has_parse_errors = bool(failed_files)
    is_empty_repo = len(source_files) == 0 and len(all_nodes) == 0 and not has_parse_errors
    parse_status = "partial_failure" if has_parse_errors else ("empty_repo" if is_empty_repo else "ok")

    meta = {
        "commit_sha": _git_head_sha(base),
        "fingerprint": fingerprint,
        "scope": scope,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "files_total": len(source_files),
        "files_parsed": len(source_files) - len(failed_files),
        "failed_files": failed_files[:50],
        "has_parse_errors": has_parse_errors,
        "is_empty_repo": is_empty_repo,
        "parse_status": parse_status,
        "reused_files": reused_count,
        "reparsed_files": reparsed_count,
    }
    cache_payload = {
        "version": _CACHE_VERSION,
        "fingerprint": fingerprint,
        "scope": scope,
        "meta": meta,
        "files": new_files_map,
        "nodes": [asdict(n) for n in all_nodes],
    }
    if commit_cache:
        commit_parse_cache(key_root, cache_dir, cache_payload)
    return all_nodes, meta, cache_payload


def parse_repo_cached(root: str | Path, cache_dir: str | Path,
                      parser=parse_repo, subdir: str | None = None,
                      exclude_patterns: list[str] | None = None,
                      languages: list[str] | None = None) -> list[CodeNode]:
    """Incrementally parse only changed/added files, retrying any previously failed files."""
    base = Path(root).resolve()
    if parser is parse_repo:
        nodes, _meta, _payload = parse_repo_with_meta(
            base,
            cache_dir,
            subdir=subdir,
            exclude_patterns=exclude_patterns,
            languages=languages,
            commit_cache=True,
        )
        return nodes

    # Custom parser function (e.g. unit test double) falls back to full call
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
    if cache_path.exists():
        try:
            prev_data = json.loads(cache_path.read_text(encoding="utf-8"))
            prev_meta = prev_data.get("meta") or {}
            if (
                prev_data.get("version") == _CACHE_VERSION
                and prev_data.get("fingerprint") == fingerprint
                and not (prev_meta.get("has_parse_errors") or prev_meta.get("failed_files"))
            ):
                return [CodeNode(**node) for node in prev_data.get("nodes", [])]
        except (OSError, ValueError, TypeError):
            pass

    nodes = parser(str(base))
    meta = {
        "commit_sha": _git_head_sha(base),
        "fingerprint": fingerprint,
        "scope": scope,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "files_total": 0,
        "files_parsed": 0,
        "failed_files": [],
        "has_parse_errors": False,
        "is_empty_repo": len(nodes) == 0,
        "parse_status": "empty_repo" if len(nodes) == 0 else "ok",
        "reused_files": 0,
        "reparsed_files": 0,
    }
    commit_parse_cache(base, cache_dir, {
        "version": _CACHE_VERSION,
        "fingerprint": fingerprint,
        "scope": scope,
        "meta": meta,
        "nodes": [asdict(n) for n in nodes],
    })
    return nodes
