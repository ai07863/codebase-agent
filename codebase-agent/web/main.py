import asyncio
import base64
import json
import logging
import queue
import re
import secrets
import shutil
import subprocess
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock, Thread
from contextlib import asynccontextmanager, contextmanager
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from config.settings import Settings
from code_parser.ast_parser import parse_repo
from code_parser.repo_cache import (
    commit_parse_cache,
    load_published_manifest,
    load_repo_branch,
    load_repo_scope,
    load_snapshot_nodes,
    parse_repo_cached,
    parse_repo_with_meta,
    read_index_metadata,
    remove_repo_cache,
    remove_snapshot_nodes,
    save_build_state,
    save_published_manifest,
    save_repo_branch,
    save_repo_scope,
    save_snapshot_nodes,
    source_fingerprint,
    _norm_scope,
)
from code_parser.relationship import build_call_graph, build_call_index, graph_data, file_level_edges
from embedding.embedder import Embedder
from retrieval.vector_store import (
    VectorStore,
    delete_collection_quietly,
    list_repo_collections,
    make_collection_name,
)
from retrieval.ast_index import ASTIndex
from retrieval.chat_index import ChatIndex
from retrieval.hybrid_search import hybrid_search_debug
from agent.router import classify_query, is_overview_query
from agent.react_loop import process_query, process_query_stream, stream_query_events
from web.models import (
    AnalyzeRequest, AnalyzeResponse, QueryRequest, QueryResponse, RepoInfo,
    PRRequest, PRResponse, FileView, Conversation, ConversationInfo, CreateConversationRequest,
    FeedbackRequest, SearchDebugRequest,
)
from web.files import resolve_repo_file, slice_lines
from web.validation import (
    RepoValidationError, origin_matches, parse_repo_url, read_origin, repo_path, validate_ref,
    validate_repo_name,
)
from web.store import ConversationStore
from analysis.report import generate_report
from analysis.pr_diff import PRDiff, diff_between_commits, fetch_pr_diff, parse_github_url
from analysis.pr_checkout import PRWorktree, CommitWorktree, PRWorktreeError


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("codebase-agent")

settings = Settings.load()
_history = ConversationStore(settings.history_db)
_chat_index: ChatIndex | None = None
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_VIEW_BYTES = 300_000
_embedder: Embedder | None = None
@dataclass
class _SnapshotHandle:
    repo_name: str
    repo_dir: Path
    snapshot_id: str
    collection_name: str
    vector_store: VectorStore | None
    ast_index: ASTIndex
    nodes: list
    manifest: dict
    ref_count: int = 0
    retired: bool = False


_indexes: dict[str, tuple[VectorStore, ASTIndex]] = {}
_index_lock = Lock()
_cache: dict[str, tuple[list, dict]] = {}
_snapshots: dict[str, dict] = {}
_handles: dict[str, _SnapshotHandle] = {}
_repo_generations: dict[str, int] = {}
_repo_locks_guard = Lock()
_repo_locks: dict[str, Lock] = {}
_stream_executor = ThreadPoolExecutor(max_workers=64, thread_name_prefix="cba-stream")
_MAX_TASKS = 100

_GATEWAY_MODELS_FALLBACK = [
    "deepseek-v4.1-flash", "deepseek-v4.1-flash-sg", "deepseek-v4.1-flash-1017",
    "hy4-preview", "hy3", "hy4std", "hy4flash", "hy4flash-free",
    "gpt-6-astra", "gpt-6.2-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna",
    "gpt-6.1-terra", "gpt-6.2-sol", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
    "grok-4.7", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "glm-5.4",
    "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3",
    "minimax-m3.1-flash", "max-model",
]
_MODELS_CACHE: dict = {"ts": 0.0, "models": []}


def _get_repo_lock(repo_name: str) -> Lock:
    with _repo_locks_guard:
        lock = _repo_locks.get(repo_name)
        if lock is None:
            lock = Lock()
            _repo_locks[repo_name] = lock
        return lock


def _allowed_hosts() -> set[str] | None:
    hosts = {h.strip().lower() for h in settings.allowed_git_hosts.split(",") if h.strip()}
    return hosts or None


def _get_chat_index() -> ChatIndex:
    global _chat_index
    if _chat_index is None:
        _chat_index = ChatIndex(settings.chroma_persist_dir)
    return _chat_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedder
    try:
        _history.fail_interrupted_tasks(time.time())
    except Exception as exc:
        logger.warning("恢复中断任务状态失败：%s", exc)
    logger.info("正在加载 Embedding 模型 %s（首次需下载）...", settings.embedding_model)
    _embedder = Embedder(settings.embedding_model)
    logger.info("模型加载完成，服务已就绪")
    yield


app = FastAPI(title="CodeBase Agent API", version="0.2.0", lifespan=lifespan)

_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or [
    "http://127.0.0.1:8000", "http://localhost:8000",
]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


def _basic_ok(header: str) -> bool:
    if not header.lower().startswith("basic "):
        return False
    try:
        raw = base64.b64decode(header[6:].strip()).decode("utf-8")
    except Exception:
        return False
    user, _, password = raw.partition(":")
    return secrets.compare_digest(user, settings.auth_user) and secrets.compare_digest(
        password, settings.auth_password
    )


def _workspace_token_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in (settings.workspace_tokens or "").split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        tok, ws = item.split("=", 1)
        tok, ws = tok.strip(), ws.strip()
        if tok and ws and _WORKSPACE_RE.fullmatch(ws):
            mapping[tok] = ws
    return mapping


def _match_workspace_token(provided: str) -> str | None:
    if not provided:
        return None
    for tok, ws in _workspace_token_map().items():
        if secrets.compare_digest(provided, tok):
            return ws
    return None


@app.middleware("http")
async def _auth_middleware(request: Request, call_next):
    path = request.url.path
    if path == "/health":
        return await call_next(request)
    token = settings.api_token
    password = settings.auth_password
    ws_tokens = _workspace_token_map()
    if not token and not password and not ws_tokens:
        return await call_next(request)

    auth = request.headers.get("authorization", "")
    authorized = bool(password and _basic_ok(auth))
    provided = request.headers.get("x-api-token") or auth
    if provided.lower().startswith("bearer "):
        provided = provided[7:]
    provided = provided.strip()

    if not authorized and ws_tokens and provided:
        bound_ws = _match_workspace_token(provided)
        if bound_ws:
            request.state.verified_workspace = bound_ws
            authorized = True
    if not authorized and token and provided:
        authorized = secrets.compare_digest(provided, token)
    if authorized:
        return await call_next(request)
    return JSONResponse(
        status_code=401,
        content={"detail": "需要登录：请输入用户名和密码"},
        headers={"WWW-Authenticate": 'Basic realm="codebase-agent", charset="UTF-8"'},
    )


_RATE_WINDOW = 60.0
_RATE_MAX_KEYS = 512
_rate_hits: dict[str, list[float]] = {}
_rate_lock = Lock()
_LOCAL_PROXIES = {"127.0.0.1", "::1"}


def _client_key(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if settings.trust_proxy_headers or peer in _LOCAL_PROXIES:
        forwarded = request.headers.get("cf-connecting-ip")
        if forwarded:
            return forwarded.strip()
    return peer


def _rate_limited(key: str) -> bool:
    limit = settings.rate_limit_per_min
    if limit <= 0:
        return False
    now = time.time()
    cutoff = now - _RATE_WINDOW
    with _rate_lock:
        if len(_rate_hits) > _RATE_MAX_KEYS:
            stale = [k for k, ts in _rate_hits.items() if not ts or ts[-1] <= cutoff]
            for k in stale:
                _rate_hits.pop(k, None)
        hits = _rate_hits.setdefault(key, [])
        hits[:] = [t for t in hits if t > cutoff]
        if len(hits) >= limit:
            return True
        hits.append(now)
    return False


@app.middleware("http")
async def _rate_limit_middleware(request: Request, call_next):
    expensive = request.method == "POST" and (
        request.url.path.startswith("/repos/") or request.url.path.startswith("/analysis/")
    )
    if expensive and _rate_limited(_client_key(request)):
        return JSONResponse(status_code=429, content={"detail": "请求过于频繁，请稍后再试"})
    return await call_next(request)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("未处理异常 %s %s：%s\n%s", request.method, request.url.path, exc, traceback.format_exc())
    detail = f"服务器内部错误：{exc}" if settings.debug else "服务器内部错误，请查看服务端日志"
    return JSONResponse(status_code=500, content={"detail": detail})
app.mount("/ui", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")


_WORKSPACE_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _workspace_id(request: Request | None) -> str:
    if request is None:
        return "default"
    verified = getattr(request.state, "verified_workspace", None)
    raw = (request.headers.get("x-workspace-id") or "").strip()
    if verified:
        if raw and raw != verified:
            raise HTTPException(
                status_code=403,
                detail="X-Workspace-Id does not match authenticated workspace",
            )
        return verified
    if not raw:
        return "default"
    if not _WORKSPACE_RE.fullmatch(raw):
        raise HTTPException(status_code=400, detail="Invalid X-Workspace-Id header")
    return raw


def _local_repos_file() -> Path:
    return Path(settings.repo_cache_dir) / "local_repos.json"


def _load_local_repos() -> dict[str, str]:
    p = _local_repos_file()
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_local_repos(mapping: dict[str, str]) -> None:
    p = _local_repos_file()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _safe_repo_path(repo_name: str) -> Path:
    try:
        name = validate_repo_name(repo_name)
    except RepoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    local_map = _load_local_repos()
    if name in local_map:
        return Path(local_map[name]).resolve()
    try:
        return repo_path(settings.repos_dir, name)
    except RepoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _ensure_repo(repo_name: str) -> Path:
    target = _safe_repo_path(repo_name)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Repository '{repo_name}' not found. Analyze it first.")
    return target


def _reject_origin_mismatch(repo_dir: Path, requested_url: str) -> None:
    existing = read_origin(repo_dir)
    if existing is None:
        raise HTTPException(
            status_code=409,
            detail=f"Repository '{repo_dir.name}' already exists but has no readable origin; delete it first.",
        )
    if not origin_matches(existing, requested_url):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Repository '{repo_dir.name}' is already used by {existing}; "
                f"refusing to reuse it for {requested_url}. Delete it first or use a different name."
            ),
        )


def _parse_nodes(repo_name: str) -> list:
    repo_path = _ensure_repo(repo_name)
    return parse_repo_cached(str(repo_path), settings.repo_cache_dir)


def _load_nodes_and_index(repo_name: str) -> tuple[list, VectorStore, ASTIndex]:
    if _embedder is None:
        raise HTTPException(status_code=503, detail="Embedding model is still loading. Try again shortly.")
    target_dir = _ensure_repo(repo_name)
    nodes, _meta, _payload = parse_repo_with_meta(str(target_dir), settings.repo_cache_dir, commit_cache=True)
    snap_id = uuid.uuid4().hex[:12]
    col_name = make_collection_name(repo_name, snap_id)
    vector_store = VectorStore(repo_name=repo_name, persist_dir=settings.chroma_persist_dir, collection_name=col_name)
    try:
        vector_store.add(nodes, _embedder)
    except Exception:
        vector_store.drop()
        raise
    call_index = build_call_index(nodes)
    ast_index = ASTIndex(nodes, call_index=call_index)
    return nodes, vector_store, ast_index


_DEFAULT_LOAD_NODES_AND_INDEX = _load_nodes_and_index


def _record_build_failure(target_dir: Path, commit_sha: str, err: Exception | str,
                          failed_files: list[dict] | None = None) -> None:
    save_build_state(target_dir, settings.repo_cache_dir, {
        "status": "failed",
        "attempted_at": datetime.now(timezone.utc).isoformat(),
        "commit_sha": commit_sha or "",
        "error": str(err)[:400],
        "failed_files": (failed_files or [])[:20],
    })


def _cleanup_retired_handle(handle: _SnapshotHandle) -> None:
    """Reclaim Chroma collection & snapshot node file ONLY after ref_count drops to zero."""
    if handle.collection_name:
        delete_collection_quietly(settings.chroma_persist_dir, handle.collection_name)
    if handle.snapshot_id:
        remove_snapshot_nodes(handle.repo_dir, settings.repo_cache_dir, handle.snapshot_id)


def _release_handle(handle: _SnapshotHandle | None) -> None:
    if handle is None:
        return
    should_cleanup = False
    with _index_lock:
        if handle.ref_count > 0:
            handle.ref_count -= 1
        if handle.retired and handle.ref_count == 0:
            should_cleanup = True
    if should_cleanup:
        _cleanup_retired_handle(handle)


def _acquire_handle(repo_name: str) -> _SnapshotHandle:
    """Atomically acquire a read lease on the active snapshot for one full request lifecycle."""
    repo_dir = _ensure_repo(repo_name)
    if _load_indexes is not _DEFAULT_LOAD_INDEXES:
        vs, ast_idx = _load_indexes(repo_name)
        meta = _active_snapshot_meta(repo_name, repo_dir)
        return _SnapshotHandle(
            repo_name=repo_name,
            repo_dir=repo_dir,
            snapshot_id=meta.get("snapshot_id", ""),
            collection_name=meta.get("collection_name", ""),
            vector_store=vs,
            ast_index=ast_idx,
            nodes=getattr(ast_idx, "nodes", []),
            manifest=meta,
            ref_count=0,
            retired=False,
        )

    with _index_lock:
        handle = _handles.get(repo_name)
        if handle is not None:
            handle.ref_count += 1
            if repo_name in _indexes:
                _indexes[repo_name] = _indexes.pop(repo_name)
            return handle

    _load_indexes(repo_name)
    with _index_lock:
        handle = _handles.get(repo_name)
        if handle is not None:
            handle.ref_count += 1
            return handle
        # Fallback if index was populated by a legacy test double via _indexes directly
        vs, ast_idx = _indexes[repo_name]
        meta = dict(_snapshots.get(repo_name) or {})
        handle = _SnapshotHandle(
            repo_name=repo_name,
            repo_dir=repo_dir,
            snapshot_id=meta.get("snapshot_id", ""),
            collection_name=meta.get("collection_name", ""),
            vector_store=vs,
            ast_index=ast_idx,
            nodes=getattr(ast_idx, "nodes", []),
            manifest=meta,
            ref_count=1,
            retired=False,
        )
        _handles[repo_name] = handle
        return handle


@contextmanager
def _lease_snapshot(repo_name: str):
    handle = _acquire_handle(repo_name)
    try:
        yield handle
    finally:
        _release_handle(handle)


def _build_and_publish_snapshot(
    repo_name: str,
    target_dir: Path,
    *,
    scan_dir: Path | None = None,
    scope: dict | None = None,
    tracked_branch: str | None = None,
    commit_git_fn=None,
    rollback_git_fn=None,
) -> tuple[list, VectorStore, ASTIndex, dict]:
    """Build AST + versioned VectorStore (reusing unchanged vectors); publish atomically only after durable manifest write."""
    # Preserve compatibility when unit tests monkeypatch _load_nodes_and_index directly.
    if _load_nodes_and_index is not _DEFAULT_LOAD_NODES_AND_INDEX:
        nodes, vector_store, ast_index = _load_nodes_and_index(repo_name)
        _store_index(repo_name, nodes, vector_store, ast_index)
        return nodes, vector_store, ast_index, _snapshots.get(repo_name, {})

    if _embedder is None:
        raise HTTPException(status_code=503, detail="Embedding model is still loading. Try again shortly.")

    parse_root = scan_dir or target_dir
    eff_scope = scope if scope is not None else load_repo_scope(target_dir, settings.repo_cache_dir)
    prev_manifest = load_published_manifest(target_dir, settings.repo_cache_dir) or {}
    old_collection = prev_manifest.get("collection_name") or ""
    old_snapshot_id = prev_manifest.get("snapshot_id") or ""
    prev_vs: VectorStore | None = None
    with _index_lock:
        old_handle = _handles.get(repo_name)
        if old_handle is not None:
            prev_vs = old_handle.vector_store
            if not old_collection:
                old_collection = old_handle.collection_name
            if not old_snapshot_id:
                old_snapshot_id = old_handle.snapshot_id
        elif not old_collection and repo_name in _snapshots:
            old_collection = _snapshots[repo_name].get("collection_name", "")

    if prev_vs is None and old_collection:
        try:
            prev_vs = VectorStore(
                repo_name=repo_name,
                persist_dir=settings.chroma_persist_dir,
                collection_name=old_collection,
            )
        except Exception:
            prev_vs = None

    eff_branch = (tracked_branch or "").strip() or load_repo_branch(target_dir, settings.repo_cache_dir)
    if not eff_branch:
        eff_branch = _current_git_branch(target_dir)

    snap_id = uuid.uuid4().hex[:12]
    staging_col = make_collection_name(repo_name, snap_id)
    staging_vs: VectorStore | None = None
    attempted_sha = ""
    failed_files: list[dict] = []
    git_committed = False
    nodes_saved = False

    try:
        nodes, meta, cache_payload = parse_repo_with_meta(
            parse_root,
            settings.repo_cache_dir,
            subdir=eff_scope["subdir"],
            exclude_patterns=eff_scope["exclude_patterns"],
            languages=eff_scope["languages"],
            commit_cache=False,
            cache_key_root=target_dir,
        )
        attempted_sha = meta.get("commit_sha", "")
        failed_files = meta.get("failed_files") or []

        # Guard against parser outage wiping a previously healthy index.
        if meta.get("files_total", 0) > 0 and meta.get("files_parsed", 0) == 0:
            raise RuntimeError(
                f"所有源码文件均解析失败（共 {meta['files_total']} 个），已中止发布并保留上一份可用索引"
            )

        staging_vs = VectorStore(
            repo_name=repo_name,
            persist_dir=settings.chroma_persist_dir,
            collection_name=staging_col,
        )
        staging_vs.add(nodes, _embedder, reuse_from=prev_vs)
        vec_stats = dict(getattr(staging_vs, "last_add_stats", {}) or {})
        call_index = build_call_index(nodes)
        ast_index = ASTIndex(nodes, call_index=call_index)

        # Persist immutable snapshot AST nodes BEFORE advancing working tree or manifest.
        nodes_file = save_snapshot_nodes(target_dir, settings.repo_cache_dir, snap_id, nodes)
        nodes_saved = True

        # Advance managed git working tree only after AST + vectors + snapshot nodes are ready.
        final_fingerprint = meta.get("fingerprint", "")
        if commit_git_fn is not None:
            commit_git_fn()
            git_committed = True
            final_fingerprint = source_fingerprint(
                target_dir,
                subdir=eff_scope["subdir"],
                exclude_patterns=eff_scope["exclude_patterns"],
                languages=eff_scope["languages"],
            )
            cache_payload["fingerprint"] = final_fingerprint
            cache_payload["meta"]["fingerprint"] = final_fingerprint
            cache_payload["meta"]["commit_sha"] = meta.get("commit_sha", "")
            files_map = cache_payload.get("files") or {}
            for rel, entry in files_map.items():
                fp = target_dir / rel
                if fp.exists():
                    try:
                        st = fp.stat()
                        entry["sig"] = f"{st.st_size}|{st.st_mtime_ns}"
                    except OSError:
                        pass

        published_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "snapshot_id": snap_id,
            "repo": repo_name,
            "collection_name": staging_col,
            "nodes_file": nodes_file,
            "branch": eff_branch,
            "commit_sha": meta.get("commit_sha", ""),
            "fingerprint": final_fingerprint,
            "scope": eff_scope,
            "embedding_model": settings.embedding_model,
            "published_at": published_at,
            "indexed_at": published_at,
            "nodes_count": len(nodes),
            "files_total": meta.get("files_total", 0),
            "files_parsed": meta.get("files_parsed", 0),
            "failed_files": failed_files,
            "has_parse_errors": bool(meta.get("has_parse_errors")),
            "is_empty_repo": bool(meta.get("is_empty_repo")),
            "parse_status": meta.get("parse_status", "ok"),
            "reused_files": meta.get("reused_files", 0),
            "reparsed_files": meta.get("reparsed_files", 0),
            "embedded_chunks": vec_stats.get("embedded_chunks", 0),
            "reused_chunks": vec_stats.get("reused_chunks", 0),
        }

        # Published manifest write + read-back verification MUST succeed before switching memory or reclaiming old data.
        save_published_manifest(target_dir, settings.repo_cache_dir, manifest)

        # Best-effort auxiliary cache updates after the published pointer is durable.
        save_repo_scope(
            target_dir, settings.repo_cache_dir,
            subdir=eff_scope["subdir"],
            exclude_patterns=eff_scope["exclude_patterns"],
            languages=eff_scope["languages"],
        )
        if eff_branch:
            save_repo_branch(target_dir, settings.repo_cache_dir, eff_branch)
        commit_parse_cache(target_dir, settings.repo_cache_dir, cache_payload)
        save_build_state(target_dir, settings.repo_cache_dir, {
            "status": "succeeded",
            "attempted_at": published_at,
            "commit_sha": manifest["commit_sha"],
            "snapshot_id": snap_id,
            "error": None,
            "failed_files": failed_files[:20],
        })

        retired_handle = _store_index(
            repo_name, nodes, staging_vs, ast_index,
            manifest=manifest, call_graph=call_index.forward, target_dir=target_dir,
        )
    except Exception as exc:
        if git_committed and rollback_git_fn is not None:
            try:
                rollback_git_fn()
            except Exception as rb_exc:
                logger.warning("回滚工作树失败：%s", rb_exc)
        if nodes_saved:
            remove_snapshot_nodes(target_dir, settings.repo_cache_dir, snap_id)
        if staging_vs is not None:
            staging_vs.drop()
        else:
            delete_collection_quietly(settings.chroma_persist_dir, staging_col)
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        _record_build_failure(target_dir, attempted_sha, detail, failed_files=failed_files)
        raise

    # Reclaim old snapshot resources only if no in-flight request still holds a lease on it.
    if retired_handle is not None:
        should_reclaim_now = False
        with _index_lock:
            retired_handle.retired = True
            should_reclaim_now = (retired_handle.ref_count == 0)
        if should_reclaim_now:
            _cleanup_retired_handle(retired_handle)
    else:
        # No in-memory handle existed (e.g. first refresh after restart); safe to reclaim disk-only previous version.
        if old_collection and old_collection != staging_col:
            delete_collection_quietly(settings.chroma_persist_dir, old_collection)
        if old_snapshot_id and old_snapshot_id != snap_id:
            remove_snapshot_nodes(target_dir, settings.repo_cache_dir, old_snapshot_id)

    return nodes, staging_vs, ast_index, manifest


_MAX_CACHED_REPOS = 6


def _evict_locked() -> None:
    while len(_indexes) > _MAX_CACHED_REPOS:
        oldest = next(iter(_indexes))
        _indexes.pop(oldest, None)
        _cache.pop(oldest, None)
        _snapshots.pop(oldest, None)
        _handles.pop(oldest, None)


def _bump_generation_locked(repo_name: str) -> int:
    gen = _repo_generations.get(repo_name, 0) + 1
    _repo_generations[repo_name] = gen
    return gen


def _load_indexes(repo_name: str):
    with _index_lock:
        if repo_name in _indexes:
            _indexes[repo_name] = _indexes.pop(repo_name)
            return _indexes[repo_name]

    # Serialize index building per repository to prevent duplicate embedding and Chroma write races.
    with _get_repo_lock(repo_name):
        with _index_lock:
            if repo_name in _indexes:
                _indexes[repo_name] = _indexes.pop(repo_name)
                return _indexes[repo_name]
            gen = _repo_generations.get(repo_name, 0)

        target_dir = _ensure_repo(repo_name)
        published = load_published_manifest(target_dir, settings.repo_cache_dir)
        if published and published.get("collection_name") and published.get("snapshot_id"):
            if _embedder is None:
                raise HTTPException(status_code=503, detail="Embedding model is still loading. Try again shortly.")
            pub_snap_id = published["snapshot_id"]
            pub_scope = published.get("scope") or load_repo_scope(target_dir, settings.repo_cache_dir)
            # Recover AST strictly from the immutable snapshot matching published collection (NEVER mix old vector + new disk AST).
            snap_nodes = load_snapshot_nodes(target_dir, settings.repo_cache_dir, pub_snap_id)
            vector_store = VectorStore(
                repo_name=repo_name,
                persist_dir=settings.chroma_persist_dir,
                collection_name=published["collection_name"],
            )
            expected_nodes = int(published.get("nodes_count", 0) or 0)
            snapshot_intact = (
                snap_nodes is not None
                and (expected_nodes == 0 or vector_store.collection.count() > 0)
            )
            if not snapshot_intact:
                logger.warning(
                    "已发布快照 %s (%s) 不完整（nodes=%s, vectors=%d），正在重建完整快照",
                    repo_name, pub_snap_id, snap_nodes is not None, vector_store.collection.count(),
                )
                _nodes, vector_store, ast_index, _manifest = _build_and_publish_snapshot(
                    repo_name, target_dir, scope=pub_scope,
                )
                return (vector_store, ast_index)

            call_index = build_call_index(snap_nodes)
            ast_index = ASTIndex(snap_nodes, call_index=call_index)
            handle = _SnapshotHandle(
                repo_name=repo_name,
                repo_dir=target_dir,
                snapshot_id=pub_snap_id,
                collection_name=published["collection_name"],
                vector_store=vector_store,
                ast_index=ast_index,
                nodes=snap_nodes,
                manifest=published,
            )
            with _index_lock:
                if _repo_generations.get(repo_name, 0) == gen:
                    _indexes[repo_name] = (vector_store, ast_index)
                    _cache[repo_name] = (snap_nodes, call_index.forward)
                    _snapshots[repo_name] = published
                    _handles[repo_name] = handle
                    _evict_locked()
                return (vector_store, ast_index)

        _nodes, vector_store, ast_index, _manifest = _build_and_publish_snapshot(repo_name, target_dir)
        return (vector_store, ast_index)


_DEFAULT_LOAD_INDEXES = _load_indexes


def _get_cached(repo_name: str):
    with _index_lock:
        if repo_name in _cache:
            return _cache[repo_name]
    with _get_repo_lock(repo_name):
        with _index_lock:
            if repo_name in _cache:
                return _cache[repo_name]
            gen = _repo_generations.get(repo_name, 0)
        target_dir = _ensure_repo(repo_name)
        published = load_published_manifest(target_dir, settings.repo_cache_dir)
        snap_nodes = (
            load_snapshot_nodes(target_dir, settings.repo_cache_dir, published["snapshot_id"])
            if (published and published.get("snapshot_id")) else None
        )
        nodes = snap_nodes if snap_nodes is not None else _parse_nodes(repo_name)
        graph = build_call_graph(nodes)
        with _index_lock:
            if _repo_generations.get(repo_name, 0) == gen:
                _cache[repo_name] = (nodes, graph)
            return (nodes, graph)


def _store_index(repo_name: str, nodes: list, vector_store: VectorStore, ast_index: ASTIndex,
                 manifest: dict | None = None, call_graph: dict | None = None,
                 target_dir: Path | None = None) -> _SnapshotHandle | None:
    graph = call_graph if call_graph is not None else build_call_graph(nodes)
    eff_manifest = manifest if manifest is not None else {}
    new_handle = _SnapshotHandle(
        repo_name=repo_name,
        repo_dir=target_dir or _safe_repo_path(repo_name),
        snapshot_id=eff_manifest.get("snapshot_id", ""),
        collection_name=eff_manifest.get("collection_name", ""),
        vector_store=vector_store,
        ast_index=ast_index,
        nodes=nodes,
        manifest=eff_manifest,
    )
    with _index_lock:
        _bump_generation_locked(repo_name)
        old_handle = _handles.get(repo_name)
        _indexes[repo_name] = (vector_store, ast_index)
        _cache[repo_name] = (nodes, graph)
        _handles[repo_name] = new_handle
        if manifest is not None:
            _snapshots[repo_name] = manifest
        _evict_locked()
    if old_handle is not None and old_handle.collection_name == new_handle.collection_name and old_handle.snapshot_id == new_handle.snapshot_id:
        return None
    return old_handle


def _active_snapshot_meta(repo_name: str, target_dir: Path) -> dict:
    with _index_lock:
        snap = _snapshots.get(repo_name)
        if snap:
            return dict(snap)
    return load_published_manifest(target_dir, settings.repo_cache_dir) or {}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    """Return the model list exposed by the gateway, with explicit availability status."""
    now = time.time()
    if _MODELS_CACHE["models"] and now - _MODELS_CACHE["ts"] < 300:
        return {"models": _MODELS_CACHE["models"], "available": True, "source": "gateway", "error": None}
    base = (settings.llm_base_url or "http://127.0.0.1:8788/v1").rstrip("/")
    headers = {}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"
    err_msg = None
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
            ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
            if ids:
                _MODELS_CACHE["ts"] = now
                _MODELS_CACHE["models"] = ids
                return {"models": ids, "available": True, "source": "gateway", "error": None}
            err_msg = "网关返回空模型列表"
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:160]
        logger.warning("list_models gateway fetch failed: %s", exc)
    return {
        "models": _GATEWAY_MODELS_FALLBACK,
        "available": False,
        "source": "fallback",
        "error": err_msg,
    }


def _current_git_branch(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "symbolic-ref", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def _git_is_dirty(repo_dir: Path) -> bool:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def _resolve_tracked_branch(repo_dir: Path, explicit_branch: str | None) -> str | None:
    if explicit_branch:
        return explicit_branch
    saved = load_repo_branch(repo_dir, settings.repo_cache_dir)
    if saved:
        return saved
    current = _current_git_branch(repo_dir)
    return current or None


def _fetch_refresh_sha(repo_dir: Path, branch: str | None) -> tuple[str, str | None]:
    """Fetch remote ref without touching the live working tree; preserves tracked branch & ancestry for --ff-only."""
    eff_branch = _resolve_tracked_branch(repo_dir, branch)
    ref_spec = eff_branch if eff_branch else "HEAD"
    fetch = subprocess.run(
        ["git", "-C", str(repo_dir), "fetch", "--no-tags", "origin", ref_spec],
        capture_output=True, text=True, timeout=180,
    )
    if fetch.returncode != 0:
        raise HTTPException(status_code=400, detail=f"Refresh fetch failed: {fetch.stderr}")
    rev = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "FETCH_HEAD"],
        capture_output=True, text=True, timeout=15,
    )
    if rev.returncode != 0 or not rev.stdout.strip():
        raise HTTPException(status_code=400, detail="Refresh failed: unable to resolve FETCH_HEAD")
    return rev.stdout.strip(), eff_branch


def _apply_git_target(repo_dir: Path, target_sha: str, branch: str | None, *, force: bool = False) -> None:
    """Safely fast-forward or switch branch; refuse silent reset --hard unless force=True."""
    if _git_is_dirty(repo_dir) and not force:
        raise HTTPException(
            status_code=409,
            detail="仓库工作区存在未提交的本地改动，已中止刷新以防止覆盖；如需丢弃改动请显式开启 force=true",
        )

    current_branch = _current_git_branch(repo_dir)
    switching_branch = bool(branch and current_branch and branch != current_branch)

    if force:
        if branch:
            cmd = ["git", "-C", str(repo_dir), "checkout", "-B", branch, target_sha]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0:
                raise HTTPException(status_code=400, detail=f"Force checkout {branch}@{target_sha[:10]} failed: {res.stderr}")
            subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", target_sha], capture_output=True, text=True, timeout=60)
            return
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "reset", "--hard", target_sha],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Force reset {target_sha[:10]} failed: {res.stderr}")
        return

    if switching_branch:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "-B", branch, target_sha],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode != 0:
            raise HTTPException(status_code=409, detail=f"切换分支 '{branch}' 失败：{res.stderr.strip()}")
        return

    # Same branch (or default): strictly fast-forward; report divergence or local-ahead instead of silently resetting.
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "merge", "--ff-only", target_sha],
        capture_output=True, text=True, timeout=60,
    )
    if res.returncode != 0 or _git_head_of(repo_dir) != target_sha:
        raise HTTPException(
            status_code=409,
            detail=(
                f"分支 '{branch or current_branch or 'HEAD'}' 已分叉或领先于远端，无法快进刷新到 {target_sha[:10]}；"
                "请检查本地仓库状态或显式传入 force=true 强制同步"
            ),
        )


def _rollback_git_head(repo_dir: Path, prev_sha: str, prev_branch: str) -> None:
    if not prev_sha:
        return
    if prev_branch:
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "-B", prev_branch, prev_sha],
            capture_output=True, text=True, timeout=60,
        )
    else:
        subprocess.run(
            ["git", "-C", str(repo_dir), "reset", "--hard", prev_sha],
            capture_output=True, text=True, timeout=60,
        )


def _resolve_requested_scope(target_dir: Path, req: AnalyzeRequest) -> dict:
    if req.subdir is not None or req.exclude_patterns is not None or req.languages is not None:
        return _norm_scope(req.subdir or "", req.exclude_patterns, req.languages)
    return load_repo_scope(target_dir, settings.repo_cache_dir)


def _analyze_repo_sync(req: AnalyzeRequest) -> AnalyzeResponse:
    local_raw = (req.local_path or "").strip()
    if local_raw:
        if not settings.allow_local_repos:
            raise HTTPException(
                status_code=403,
                detail="Local repository analysis is disabled (set ALLOW_LOCAL_REPOS=1 to enable)",
            )
        target_dir = Path(local_raw).expanduser().resolve()
        if not target_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"Local directory not found: {local_raw}")
        try:
            repo_name = validate_repo_name(target_dir.name)
        except RepoValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with _get_repo_lock(repo_name):
            local_map = _load_local_repos()
            was_registered = repo_name in local_map
            local_map[repo_name] = str(target_dir)
            _save_local_repos(local_map)
            scope = _resolve_requested_scope(target_dir, req)
            try:
                nodes, _vs, _ast, _manifest = _build_and_publish_snapshot(
                    repo_name, target_dir, scope=scope,
                )
            except Exception:
                if not was_registered:
                    local_map.pop(repo_name, None)
                    _save_local_repos(local_map)
                raise
        return AnalyzeResponse(repo_name=repo_name, nodes_count=len(nodes), status="analyzed")

    repos_dir = Path(settings.repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)
    try:
        repo_name = parse_repo_url(req.repo_url, allowed_hosts=_allowed_hosts())
        repo_dir = repo_path(repos_dir, repo_name)
        branch = validate_ref(req.branch)
    except RepoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _get_repo_lock(repo_name):
        if repo_dir.exists():
            _reject_origin_mismatch(repo_dir, req.repo_url)
            scope = _resolve_requested_scope(repo_dir, req)
            if (req.refresh or branch) and _load_nodes_and_index is _DEFAULT_LOAD_NODES_AND_INDEX:
                if _git_is_dirty(repo_dir) and not req.force:
                    raise HTTPException(
                        status_code=409,
                        detail="仓库工作区存在未提交的本地改动，已中止刷新以防止覆盖；如需丢弃改动请显式开启 force=true",
                    )
                prev_sha = _git_head_of(repo_dir)
                prev_branch = _current_git_branch(repo_dir)
                target_sha, target_branch = _fetch_refresh_sha(repo_dir, branch)
                try:
                    with CommitWorktree(repo_dir, target_sha, label="refresh") as staging_tree:
                        nodes, _vs, _ast, _manifest = _build_and_publish_snapshot(
                            repo_name,
                            repo_dir,
                            scan_dir=staging_tree,
                            scope=scope,
                            tracked_branch=target_branch,
                            commit_git_fn=lambda: _apply_git_target(repo_dir, target_sha, target_branch, force=req.force),
                            rollback_git_fn=lambda: _rollback_git_head(repo_dir, prev_sha, prev_branch),
                        )
                except PRWorktreeError as exc:
                    _record_build_failure(repo_dir, target_sha, exc)
                    raise HTTPException(status_code=500, detail=f"Staging worktree failed: {exc}") from exc
            else:
                eff_branch = branch
                if req.refresh or branch:
                    target_sha, eff_branch = _fetch_refresh_sha(repo_dir, branch)
                    _apply_git_target(repo_dir, target_sha, eff_branch, force=req.force)
                nodes, _vs, _ast, _manifest = _build_and_publish_snapshot(
                    repo_name, repo_dir, scope=scope, tracked_branch=eff_branch,
                )
        else:
            cmd = ["git", "clone", "--depth", "1"]
            if branch:
                cmd.extend(["--branch", branch])
            cmd.extend(["--", req.repo_url, str(repo_dir)])
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if result.returncode != 0:
                raise HTTPException(status_code=400, detail=f"Clone failed: {result.stderr}")
            scope = _resolve_requested_scope(repo_dir, req)
            cloned_branch = branch or _current_git_branch(repo_dir)
            nodes, _vs, _ast, _manifest = _build_and_publish_snapshot(
                repo_name, repo_dir, scope=scope, tracked_branch=cloned_branch,
            )

    return AnalyzeResponse(repo_name=repo_name, nodes_count=len(nodes), status="analyzed")


@app.post("/repos/analyze", response_model=AnalyzeResponse)
def analyze_repo(req: AnalyzeRequest):
    return _analyze_repo_sync(req)


def _run_analyze_task(task_id: str, req: AnalyzeRequest) -> None:
    _history.update_task(task_id, status="running")
    try:
        res = _analyze_repo_sync(req)
        _history.update_task(
            task_id,
            status="done",
            result=res.model_dump(),
            finished_at=time.time(),
        )
    except HTTPException as exc:
        _history.update_task(
            task_id,
            status="failed",
            error=str(exc.detail),
            status_code=exc.status_code,
            finished_at=time.time(),
        )
    except Exception as exc:
        _history.update_task(
            task_id,
            status="failed",
            error=str(exc),
            status_code=500,
            finished_at=time.time(),
        )
    finally:
        try:
            _history.prune_finished_tasks(keep=_MAX_TASKS)
        except Exception as exc:
            logger.warning("清理历史任务失败：%s", exc)


@app.post("/repos/analyze/async")
def analyze_repo_async(req: AnalyzeRequest, request: Request):
    ws = _workspace_id(request)
    local_raw = (req.local_path or "").strip()
    if local_raw:
        if not settings.allow_local_repos:
            raise HTTPException(
                status_code=403,
                detail="Local repository analysis is disabled (set ALLOW_LOCAL_REPOS=1 to enable)",
            )
        target_dir = Path(local_raw).expanduser().resolve()
        if not target_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"Local directory not found: {local_raw}")
        try:
            repo_name = validate_repo_name(target_dir.name)
        except RepoValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        try:
            repo_name = parse_repo_url(req.repo_url, allowed_hosts=_allowed_hosts())
            validate_ref(req.branch)
        except RepoValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_id = uuid.uuid4().hex
    _history.create_task(task_id, repo_name, time.time(), workspace_id=ws)
    _history.prune_finished_tasks(keep=_MAX_TASKS)
    Thread(target=_run_analyze_task, args=(task_id, req), daemon=True).start()
    return {"task_id": task_id, "repo_name": repo_name, "status": "queued"}


@app.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request):
    ws = _workspace_id(request)
    task = _history.get_task(task_id, workspace_id=ws)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.post("/repos/{repo_name}/refresh")
def refresh_repo_async(repo_name: str, request: Request, force: bool = False):
    target = _ensure_repo(repo_name)
    local_map = _load_local_repos()
    if repo_name in local_map:
        req = AnalyzeRequest(local_path=local_map[repo_name], refresh=True, force=force)
        return analyze_repo_async(req, request)
    origin = read_origin(target)
    if not origin:
        raise HTTPException(status_code=400, detail=f"Repository '{repo_name}' has no readable origin")
    tracked = _resolve_tracked_branch(target, None)
    req = AnalyzeRequest(repo_url=origin, branch=tracked, refresh=True, force=force)
    return analyze_repo_async(req, request)


@app.get("/repos", response_model=list[RepoInfo])
def list_repos():
    repos_dir = Path(settings.repos_dir)
    with _index_lock:
        known_counts = {name: len(nodes) for name, (nodes, _) in _cache.items()}
    seen: set[str] = set()
    results = []
    if repos_dir.exists():
        for d in repos_dir.iterdir():
            if not d.is_dir():
                continue
            try:
                name = validate_repo_name(d.name)
            except RepoValidationError:
                continue
            seen.add(name)
            results.append(RepoInfo(name=name, analyzed=True, nodes_count=known_counts.get(name)))
    for name, path_str in _load_local_repos().items():
        if name not in seen and Path(path_str).is_dir():
            results.append(RepoInfo(name=name, analyzed=True, nodes_count=known_counts.get(name)))
    return results


@app.get("/repos/{repo_name}/index-status")
def repo_index_status(repo_name: str):
    target = _ensure_repo(repo_name)
    meta = read_index_metadata(target, settings.repo_cache_dir)
    with _index_lock:
        in_memory = repo_name in _indexes
        mem_nodes = len(_cache[repo_name][0]) if repo_name in _cache else None
        mem_snap = dict(_snapshots[repo_name]) if repo_name in _snapshots else None
    if mem_snap:
        meta["active_snapshot_id"] = mem_snap.get("snapshot_id") or meta.get("active_snapshot_id", "")
        meta["active_commit_sha"] = mem_snap.get("commit_sha") or meta.get("active_commit_sha", "")
        meta["active_collection"] = mem_snap.get("collection_name") or meta.get("active_collection", "")
        meta["published_at"] = mem_snap.get("published_at") or meta.get("published_at")
    meta.update({
        "repo": repo_name,
        "embedding_model": settings.embedding_model,
        "in_memory": in_memory,
        "is_local": repo_name in _load_local_repos(),
        "nodes_count": mem_nodes if mem_nodes is not None else meta.get("nodes_count", 0),
    })
    return meta


@app.post("/repos/{repo_name}/search/debug")
def debug_search(repo_name: str, req: SearchDebugRequest):
    _ensure_repo(repo_name)
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="query must not be empty")
    k = max(1, min(20, int(req.k or 5)))
    route = classify_query(q)
    overview = is_overview_query(q)
    with _lease_snapshot(repo_name) as handle:
        channels = hybrid_search_debug(q, handle.vector_store, handle.ast_index, _embedder, k=k)
        snap_id = handle.snapshot_id
        commit_sha = handle.manifest.get("commit_sha", "")
    return {
        "repo": repo_name,
        "query": q,
        "k": k,
        "route": route,
        "overview": overview,
        "snapshot_id": snap_id,
        "commit_sha": commit_sha,
        **channels,
    }


@app.get("/repos/{repo_name}/status", response_model=RepoInfo)
def repo_status(repo_name: str):
    target = _safe_repo_path(repo_name)
    if not target.exists():
        return RepoInfo(name=repo_name, analyzed=False)
    nodes, _ = _get_cached(repo_name)
    return RepoInfo(name=repo_name, analyzed=True, nodes_count=len(nodes))


def _load_query_history(req: QueryRequest, workspace_id: str = "default") -> tuple[list[dict], list[dict]]:
    conv_id = req.conversation_id
    history = []
    verified_cids: list[str] = []

    for cid in (req.context_conversation_id, conv_id):
        if not cid:
            continue
        conv = _history.get(cid, workspace_id=workspace_id)
        if conv is None:
            # Block cross-workspace access to another tenant's conversation history/vectors.
            if _history.get(cid) is not None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            continue
        verified_cids.append(cid)
        history.extend({"role": m["role"], "content": m["content"]} for m in conv["messages"][-6:])

    recall = []
    if _embedder is not None and verified_cids:
        seen = {(m["role"], m["content"]) for m in history}
        for cid in dict.fromkeys(verified_cids):
            try:
                for m in _get_chat_index().query(cid, req.question, _embedder, k=4):
                    key = (m["role"], m["text"])
                    if key not in seen:
                        seen.add(key)
                        recall.append(m)
            except Exception as exc:
                logger.warning("chat recall failed: %s", exc)
        recall = recall[:5]
    return history, recall


def _persist_turn(conv_id: str | None, question: str, answer: str, workspace_id: str = "default") -> None:
    if not conv_id:
        return
    if not _history.belongs_to(conv_id, workspace_id):
        logger.warning("Refusing cross-workspace write to conversation %s from workspace %s", conv_id, workspace_id)
        return
    for role, text in (("user", question), ("assistant", answer)):
        try:
            mid = _history.add_message(conv_id, role, text, workspace_id=workspace_id)
        except PermissionError:
            return
        if _embedder is not None:
            try:
                _get_chat_index().add(conv_id, mid, role, text, _embedder)
            except Exception as exc:
                logger.warning("chat index failed: %s", exc)


@app.post("/repos/{repo_name}/query", response_model=QueryResponse)
def query_repo(repo_name: str, req: QueryRequest, request: Request):
    ws = _workspace_id(request)
    repo_path = _ensure_repo(repo_name)
    conv_id = req.conversation_id
    history, recall = _load_query_history(req, workspace_id=ws)

    trace = {
        "repo": repo_name,
        "workspace_id": ws,
        "conversation_id": conv_id,
        "context_conversation_id": req.context_conversation_id,
        "question": req.question,
    }
    trace_id: int | None = None
    with _lease_snapshot(repo_name) as handle:
        snap = handle.manifest
        try:
            answer = process_query(
                req.question, str(repo_path), handle.vector_store, handle.ast_index, _embedder,
                settings, history=history, recall=recall, trace=trace,
                model=req.model,
                index_version=handle.snapshot_id or snap.get("fingerprint") or "",
                commit_sha=snap.get("commit_sha") or None,
                snapshot_id=handle.snapshot_id or "",
                scope=snap.get("scope"),
            )
        finally:
            try:
                trace_id = _history.add_trace(trace, workspace_id=ws)
            except Exception as exc:
                logger.warning("trace store failed: %s", exc)
    if trace.get("llm_ok", True) and trace.get("status", "completed") == "completed":
        _persist_turn(conv_id, req.question, answer, workspace_id=ws)
    return QueryResponse(
        answer=answer,
        repo_name=repo_name,
        conversation_id=conv_id,
        trace_id=trace_id,
        commit_sha=trace.get("commit_sha", ""),
        snapshot_id=trace.get("snapshot_id", ""),
        citations=trace.get("citations") or [],
    )


@app.post("/repos/{repo_name}/query/stream")
def query_repo_stream(repo_name: str, req: QueryRequest, request: Request):
    ws = _workspace_id(request)
    repo_path = _ensure_repo(repo_name)
    conv_id = req.conversation_id
    history, recall = _load_query_history(req, workspace_id=ws)
    handle = _acquire_handle(repo_name)
    snap = handle.manifest

    trace = {
        "repo": repo_name,
        "workspace_id": ws,
        "conversation_id": conv_id,
        "context_conversation_id": req.context_conversation_id,
        "question": req.question,
    }
    cancel_event = Event()
    ev_queue: queue.Queue = queue.Queue()
    _SENTINEL = object()

    def _producer():
        try:
            for ev in stream_query_events(
                req.question, str(repo_path), handle.vector_store, handle.ast_index, _embedder,
                settings, history=history, recall=recall, trace=trace,
                model=req.model, cancel_event=cancel_event,
                index_version=handle.snapshot_id or snap.get("fingerprint") or "",
                commit_sha=snap.get("commit_sha") or None,
                snapshot_id=handle.snapshot_id or "",
                scope=snap.get("scope"),
            ):
                ev_queue.put(("ev", ev))
                if cancel_event.is_set():
                    break
        except Exception as exc:
            ev_queue.put(("err", exc))
        finally:
            _release_handle(handle)
            ev_queue.put((_SENTINEL, None))

    _stream_executor.submit(_producer)

    async def event_gen():
        collected: list[str] = []
        trace_id: int | None = None
        stream_status = "completed"
        stream_error: str | None = None
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    stream_status = "cancelled"
                    break
                try:
                    kind, payload_obj = ev_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.02)
                    continue
                if kind is _SENTINEL:
                    break
                if kind == "err":
                    raise payload_obj
                ev = payload_obj
                if ev.get("type") == "chunk" and ev.get("content"):
                    collected.append(ev["content"])
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

            if stream_status != "cancelled":
                stream_status = trace.get("status") or (
                    "completed" if trace.get("llm_ok", True) else ("partial" if collected else "failed")
                )
                stream_error = trace.get("llm_error")
        except asyncio.CancelledError:
            cancel_event.set()
            stream_status = "cancelled"
            trace["status"] = "cancelled"
            trace["llm_ok"] = False
            raise
        except Exception as exc:
            stream_error = f"{type(exc).__name__}: {exc}"[:200]
            trace["llm_ok"] = False
            trace["llm_error"] = stream_error
            trace["fallback"] = True
            stream_status = "partial" if collected else "failed"
            trace["status"] = stream_status
            err_payload = json.dumps({"type": "error", "detail": stream_error, "status": stream_status}, ensure_ascii=False)
            yield f"data: {err_payload}\n\n"
        finally:
            cancel_event.set()
            try:
                trace_id = _history.add_trace(trace, workspace_id=ws)
            except Exception as exc:
                logger.warning("trace store failed: %s", exc)
            answer = "".join(collected)
            if stream_status == "completed" and trace.get("llm_ok", True) and answer:
                _persist_turn(conv_id, req.question, answer, workspace_id=ws)

        done_payload = json.dumps({
            "type": "done",
            "status": stream_status,
            "error": stream_error,
            "finish_reason": trace.get("finish_reason"),
            "repo_name": repo_name,
            "conversation_id": conv_id,
            "trace_id": trace_id,
            "commit_sha": trace.get("commit_sha", ""),
            "snapshot_id": trace.get("snapshot_id", ""),
            "citations": trace.get("citations") or [],
        }, ensure_ascii=False)
        yield f"data: {done_payload}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/conversations", response_model=list[ConversationInfo])
def list_conversations(request: Request):
    return _history.list(workspace_id=_workspace_id(request))


@app.get("/traces")
def list_traces(request: Request, limit: int = 50):
    return _history.recent_traces(limit, workspace_id=_workspace_id(request))


@app.post("/feedback")
def submit_feedback(fb: FeedbackRequest, request: Request):
    if fb.rating not in (-1, 1):
        raise HTTPException(status_code=400, detail="rating must be 1 or -1")
    ws = _workspace_id(request)
    if fb.conversation_id and _history.get(fb.conversation_id) is not None and not _history.belongs_to(fb.conversation_id, ws):
        raise HTTPException(status_code=404, detail="Conversation not found")
    if fb.trace_id is not None and not _history.trace_belongs_to(fb.trace_id, ws):
        raise HTTPException(status_code=404, detail="Trace not found")
    _history.add_feedback(fb.model_dump(), workspace_id=ws)
    return {"ok": True}


@app.get("/metrics/summary")
def metrics_summary(request: Request, days: int = 7):
    m = _history.metrics_summary(days, workspace_id=_workspace_id(request))
    budget = settings.llm_budget_usd
    m["budget_usd"] = budget
    m["budget_used_pct"] = round(m["cost_total"] / budget, 4) if budget > 0 else None
    return m


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
def metrics_prometheus(request: Request, days: int = 7):
    m = _history.metrics_summary(days, workspace_id=_workspace_id(request))
    budget = settings.llm_budget_usd
    m["budget_used_pct"] = round(m["cost_total"] / budget, 4) if budget > 0 else None
    gauges = {
        "cba_queries_total": m["queries"],
        "cba_cached_total": m["cached"],
        "cba_llm_errors_total": m["llm_errors"],
        "cba_success_rate": m["success_rate"],
        "cba_cache_rate": m["cache_rate"],
        "cba_latency_p50_ms": m["latency_p50_ms"],
        "cba_latency_p95_ms": m["latency_p95_ms"],
        "cba_feedback_up": m["feedback_up"],
        "cba_feedback_down": m["feedback_down"],
        "cba_feedback_good_rate": m["feedback_good_rate"],
        "cba_cost_total": m["cost_total"],
        "cba_budget_used_pct": m["budget_used_pct"],
        "cba_fallbacks_total": m["fallbacks"],
    }
    lines = []
    for name, value in gauges.items():
        if value is None:
            continue
        lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name} {value}")
    return "\n".join(lines) + "\n"


@app.post("/conversations", response_model=Conversation)
def create_conversation(req: CreateConversationRequest, request: Request):
    ws = _workspace_id(request)
    conv_id = _history.create(req.repo, req.title, workspace_id=ws)
    return _history.get(conv_id, workspace_id=ws)


@app.get("/conversations/{conv_id}", response_model=Conversation)
def get_conversation(conv_id: str, request: Request):
    conv = _history.get(conv_id, workspace_id=_workspace_id(request))
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: str, request: Request):
    ws = _workspace_id(request)
    deleted = _history.delete(conv_id, workspace_id=ws)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    try:
        _get_chat_index().delete(conv_id)
    except Exception as exc:
        logger.warning("删除对话向量集合失败：%s", exc)
    return {"status": "deleted"}


@app.delete("/repos/{repo_name}")
def delete_repo(repo_name: str, request: Request):
    ws = _workspace_id(request)
    target = _safe_repo_path(repo_name)
    cleanup: dict[str, str] = {"chroma": "ok", "cache": "ok", "history": "ok", "disk": "ok"}
    with _get_repo_lock(repo_name):
        other_ws_active = _history.has_other_workspace_conversations(repo_name, ws)
        try:
            conv_ids = _history.delete_by_repo(repo_name, workspace_id=ws)
            for cid in conv_ids:
                _get_chat_index().delete(cid)
            if other_ws_active:
                cleanup["history"] = "ok (current workspace only; other workspaces preserved)"
        except Exception as exc:
            cleanup["history"] = f"error: {exc}"
            logger.warning("清理关联对话失败：%s", exc)

        if other_ws_active:
            cleanup["chroma"] = "preserved (in use by another workspace)"
            cleanup["cache"] = "preserved (in use by another workspace)"
            cleanup["disk"] = "preserved (in use by another workspace)"
            return {"status": "deleted_workspace_data", "repo": repo_name, "cleanup": cleanup}

        with _index_lock:
            _bump_generation_locked(repo_name)
            _indexes.pop(repo_name, None)
            _cache.pop(repo_name, None)
            old_snap = _snapshots.pop(repo_name, None)
            old_handle = _handles.pop(repo_name, None)
            if old_handle is not None:
                old_handle.retired = True
        try:
            cols_to_drop = set(list_repo_collections(settings.chroma_persist_dir, repo_name))
            cols_to_drop.add(make_collection_name(repo_name))
            pub = load_published_manifest(target, settings.repo_cache_dir) or {}
            if pub.get("collection_name"):
                cols_to_drop.add(pub["collection_name"])
            if old_snap and old_snap.get("collection_name"):
                cols_to_drop.add(old_snap["collection_name"])
            for col_name in cols_to_drop:
                delete_collection_quietly(settings.chroma_persist_dir, col_name)
        except Exception as exc:
            cleanup["chroma"] = f"warning: {exc}"
            logger.warning("删除集合失败：%s", exc)
        try:
            remove_repo_cache(target, settings.repo_cache_dir)
        except Exception as exc:
            cleanup["cache"] = f"error: {exc}"
            logger.warning("清理缓存失败：%s", exc)
        local_map = _load_local_repos()
        if repo_name in local_map:
            local_map.pop(repo_name, None)
            _save_local_repos(local_map)
            cleanup["disk"] = "skipped (local repo preserved)"
        elif target.exists():
            try:
                shutil.rmtree(target)
            except Exception as exc:
                cleanup["disk"] = f"error: {exc}"
                logger.error("删除仓库目录失败 %s：%s", target, exc)
            if target.exists():
                if cleanup["disk"] == "ok":
                    cleanup["disk"] = "error: directory still exists after removal"
                return JSONResponse(
                    status_code=500,
                    content={
                        "status": "partial_delete",
                        "repo": repo_name,
                        "cleanup": cleanup,
                        "detail": f"删除仓库目录失败（可重试）：{cleanup['disk']}",
                    },
                )
    return {"status": "deleted", "repo": repo_name, "cleanup": cleanup}


def _safe_rel_posix(path: str) -> str:
    rel = (path or "").replace("\\", "/").strip()
    if not rel or rel.startswith("/") or ".." in Path(rel).parts or ":" in rel:
        raise ValueError("Invalid path")
    return rel.lstrip("./")


class _GitBlobMiss(Exception):
    pass


@lru_cache(maxsize=64)
def _read_git_blob_cached(repo_path_str: str, commit_sha: str, rel_posix: str) -> bytes:
    """Cache immutable git commit blob bytes to avoid spawning git.exe on every viewer page flip."""
    show = subprocess.run(
        ["git", "-C", repo_path_str, "show", f"{commit_sha}:{rel_posix}"],
        capture_output=True, timeout=10,
    )
    if show.returncode != 0:
        raise _GitBlobMiss()
    raw_bytes = show.stdout
    if len(raw_bytes) > _MAX_VIEW_BYTES:
        raise HTTPException(status_code=413, detail="File too large to display")
    return raw_bytes


@app.get("/repos/{repo_name}/file", response_model=FileView)
def read_repo_file(repo_name: str, path: str, start: int = 1, end: int = 0, ref: str | None = None):
    repo_path = _ensure_repo(repo_name)
    clean_ref = (ref or "").strip()
    ref_fallback = False

    if clean_ref and _SHA_RE.fullmatch(clean_ref):
        try:
            rel_posix = _safe_rel_posix(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            raw_bytes = _read_git_blob_cached(str(repo_path), clean_ref, rel_posix)
        except _GitBlobMiss:
            ref_fallback = True
        else:
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(status_code=415, detail="Binary or non-UTF-8 file") from exc
            window = slice_lines(text, start, end)
            return FileView(
                path=path, content=window["content"], start=max(1, start),
                end=end or window["total_lines"], total_lines=window["total_lines"],
                first_line=window["first_line"], ref=clean_ref, ref_fallback=False,
            )

    try:
        target = resolve_repo_file(repo_path, path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"File not found: {path}") from exc

    if target.stat().st_size > _MAX_VIEW_BYTES:
        raise HTTPException(status_code=413, detail="File too large to display")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=415, detail="Binary or non-UTF-8 file") from exc

    window = slice_lines(text, start, end)
    return FileView(
        path=path, content=window["content"], start=max(1, start),
        end=end or window["total_lines"], total_lines=window["total_lines"],
        first_line=window["first_line"], ref=clean_ref, ref_fallback=ref_fallback,
    )


@app.get("/repos/{repo_name}/graph")
def get_graph(repo_name: str):
    _ensure_repo(repo_name)
    nodes, graph = _get_cached(repo_name)
    data = graph_data(nodes, call_graph=graph)
    data["graph"] = graph
    data["file_edges"] = file_level_edges(nodes)
    return data


def _git_head_of(repo_dir: Path) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=10,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


@app.post("/analysis/pr", response_model=PRResponse)
def analyze_pr(req: PRRequest):
    pr_info = parse_github_url(req.pr_url)
    if not pr_info:
        raise HTTPException(status_code=400, detail=f"Invalid PR URL: {req.pr_url}")

    try:
        repo_name = validate_repo_name(pr_info.repo)
        owner = validate_repo_name(pr_info.owner)
        repo_dir = _safe_repo_path(repo_name)
    except RepoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if repo_dir.exists():
        _reject_origin_mismatch(repo_dir, f"https://github.com/{owner}/{repo_name}.git")
    else:
        cmd = ["git", "clone", "--depth", "1",
               f"https://github.com/{owner}/{repo_name}.git", str(repo_dir)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Clone of {repo_name} failed: {result.stderr}")

    try:
        diff = fetch_pr_diff(req.pr_url, req.github_token)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch PR diff: {exc}") from exc

    analysis_warnings: list[str] = []

    def _run_with_head_tree(head_tree: Path) -> dict:
        if diff.pr.head_sha:
            actual_head = _git_head_of(head_tree)
            if actual_head and not actual_head.startswith(diff.pr.head_sha) and not diff.pr.head_sha.startswith(actual_head):
                analysis_warnings.append(
                    f"检出的 PR 源码提交 ({actual_head[:10]}) 与 Diff 记录的 head SHA ({diff.pr.head_sha[:10]}) 不一致，分析结果可能存在版本偏移"
                )
        if diff.pr.base_sha:
            try:
                with CommitWorktree(repo_dir, diff.pr.base_sha, label="base") as base_tree:
                    # Prefer local git diff across the exact checked-out base & head commits to eliminate API drift.
                    effective_diff = diff
                    if diff.pr.head_sha:
                        local_files = diff_between_commits(repo_dir, diff.pr.base_sha, diff.pr.head_sha)
                        if local_files is not None:
                            effective_diff = PRDiff(pr=diff.pr, files=local_files)
                    return generate_report(
                        effective_diff, str(head_tree), settings,
                        base_repo_path=str(base_tree),
                        analysis_warnings=analysis_warnings,
                    )
            except PRWorktreeError as base_exc:
                logger.warning("无法检出 PR base SHA %s，跳过删除函数对比：%s", diff.pr.base_sha, base_exc)
                analysis_warnings.append(
                    f"未能检出 PR base 提交（{diff.pr.base_sha[:10]}），已跳过删除函数静态对比"
                )
                return generate_report(
                    diff, str(head_tree), settings,
                    base_repo_path=None,
                    analysis_warnings=analysis_warnings,
                )
        analysis_warnings.append("PR 元数据缺少 base SHA，已跳过删除函数静态对比")
        return generate_report(
            diff, str(head_tree), settings,
            base_repo_path=None,
            analysis_warnings=analysis_warnings,
        )

    # Pin checkout to diff.pr.head_sha whenever possible so new pushes during analysis cannot cause drift.
    if diff.pr.head_sha:
        try:
            with CommitWorktree(repo_dir, diff.pr.head_sha, label="head") as head_tree:
                report = _run_with_head_tree(head_tree)
            return PRResponse(**report)
        except PRWorktreeError as sha_exc:
            logger.info("直接检出 head SHA %s 失败，回退至 PR ref：%s", diff.pr.head_sha, sha_exc)

    try:
        with PRWorktree(repo_dir, pr_info.number) as worktree:
            report = _run_with_head_tree(worktree)
    except PRWorktreeError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to check out PR head: {exc}") from exc
    return PRResponse(**report)
