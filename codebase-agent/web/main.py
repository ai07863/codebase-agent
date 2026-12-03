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
from pathlib import Path
from threading import Event, Lock, Thread
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from config.settings import Settings
from code_parser.ast_parser import parse_repo
from code_parser.repo_cache import (
    load_repo_scope,
    parse_repo_cached,
    read_index_metadata,
    remove_repo_cache,
    save_repo_scope,
)
from code_parser.relationship import build_call_graph, graph_data, file_level_edges
from embedding.embedder import Embedder
from retrieval.vector_store import VectorStore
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
from analysis.pr_diff import fetch_pr_diff, parse_github_url
from analysis.pr_checkout import PRWorktree, CommitWorktree, PRWorktreeError


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("codebase-agent")

settings = Settings.load()
_history = ConversationStore(settings.history_db)
_chat_index: ChatIndex | None = None
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_VIEW_BYTES = 300_000
_embedder: Embedder | None = None
_indexes: dict[str, tuple[VectorStore, ASTIndex]] = {}
_index_lock = Lock()
_cache: dict[str, tuple[list, dict]] = {}
_repo_generations: dict[str, int] = {}
_repo_locks_guard = Lock()
_repo_locks: dict[str, Lock] = {}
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


@app.middleware("http")
async def _auth_middleware(request: Request, call_next):
    path = request.url.path
    if path == "/health":
        return await call_next(request)
    token = settings.api_token
    password = settings.auth_password
    if not token and not password:
        return await call_next(request)

    auth = request.headers.get("authorization", "")
    authorized = password and _basic_ok(auth)
    if not authorized and token:
        provided = request.headers.get("x-api-token") or auth
        if provided.lower().startswith("bearer "):
            provided = provided[7:]
        authorized = secrets.compare_digest(provided.strip(), token)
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


def _workspace_id(request: Request | None) -> str:
    if request is None:
        return "default"
    raw = (request.headers.get("x-workspace-id") or "").strip()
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
    nodes = _parse_nodes(repo_name)
    vector_store = VectorStore(repo_name=repo_name, persist_dir=settings.chroma_persist_dir)
    vector_store.add(nodes, _embedder)
    ast_index = ASTIndex(nodes)
    return nodes, vector_store, ast_index


_MAX_CACHED_REPOS = 6


def _evict_locked() -> None:
    while len(_indexes) > _MAX_CACHED_REPOS:
        oldest = next(iter(_indexes))
        _indexes.pop(oldest, None)
        _cache.pop(oldest, None)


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
            cached = _cache.get(repo_name)
            gen = _repo_generations.get(repo_name, 0)

        if cached is not None:
            nodes, graph = cached
        else:
            nodes = _parse_nodes(repo_name)
            graph = build_call_graph(nodes)
        if _embedder is None:
            raise HTTPException(status_code=503, detail="Embedding model is still loading. Try again shortly.")
        vector_store = VectorStore(repo_name=repo_name, persist_dir=settings.chroma_persist_dir)
        vector_store.add(nodes, _embedder)
        ast_index = ASTIndex(nodes)
        with _index_lock:
            if _repo_generations.get(repo_name, 0) == gen:
                _indexes[repo_name] = (vector_store, ast_index)
                _cache[repo_name] = (nodes, graph)
                _evict_locked()
            return (vector_store, ast_index)


def _get_cached(repo_name: str):
    with _index_lock:
        if repo_name in _cache:
            return _cache[repo_name]
    with _get_repo_lock(repo_name):
        with _index_lock:
            if repo_name in _cache:
                return _cache[repo_name]
            gen = _repo_generations.get(repo_name, 0)
        nodes = _parse_nodes(repo_name)
        graph = build_call_graph(nodes)
        with _index_lock:
            if _repo_generations.get(repo_name, 0) == gen:
                _cache[repo_name] = (nodes, graph)
            return (nodes, graph)


def _store_index(repo_name: str, nodes: list, vector_store: VectorStore, ast_index: ASTIndex) -> None:
    with _index_lock:
        _bump_generation_locked(repo_name)
        _indexes[repo_name] = (vector_store, ast_index)
        _cache[repo_name] = (nodes, build_call_graph(nodes))
        _evict_locked()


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


def _refresh_repo(repo_dir: Path, branch: str | None) -> None:
    if branch:
        fetch = subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", branch],
            capture_output=True, text=True, timeout=180,
        )
        if fetch.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Fetch branch '{branch}' failed: {fetch.stderr}")
        checkout = subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "-B", branch, "FETCH_HEAD"],
            capture_output=True, text=True, timeout=60,
        )
        if checkout.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Checkout branch '{branch}' failed: {checkout.stderr}")
    else:
        pull = subprocess.run(
            ["git", "-C", str(repo_dir), "pull", "--ff-only"],
            capture_output=True, text=True, timeout=180,
        )
        if pull.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Refresh failed: {pull.stderr}")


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
            local_map[repo_name] = str(target_dir)
            _save_local_repos(local_map)
            if req.subdir is not None or req.exclude_patterns is not None or req.languages is not None:
                save_repo_scope(
                    target_dir, settings.repo_cache_dir,
                    subdir=req.subdir or "",
                    exclude_patterns=req.exclude_patterns,
                    languages=req.languages,
                )
            # Atomic swap: only replace live index after the new snapshot succeeds.
            nodes, vector_store, ast_index = _load_nodes_and_index(repo_name)
            _store_index(repo_name, nodes, vector_store, ast_index)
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
            if req.refresh or branch:
                _refresh_repo(repo_dir, branch)
        else:
            cmd = ["git", "clone", "--depth", "1"]
            if branch:
                cmd.extend(["--branch", branch])
            cmd.extend(["--", req.repo_url, str(repo_dir)])
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if result.returncode != 0:
                raise HTTPException(status_code=400, detail=f"Clone failed: {result.stderr}")

        if req.subdir is not None or req.exclude_patterns is not None or req.languages is not None:
            save_repo_scope(
                repo_dir, settings.repo_cache_dir,
                subdir=req.subdir or "",
                exclude_patterns=req.exclude_patterns,
                languages=req.languages,
            )

        # Atomic swap: keep previous live index untouched if parsing or embedding fails.
        nodes, vector_store, ast_index = _load_nodes_and_index(repo_name)
        _store_index(repo_name, nodes, vector_store, ast_index)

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
def refresh_repo_async(repo_name: str, request: Request):
    target = _ensure_repo(repo_name)
    local_map = _load_local_repos()
    if repo_name in local_map:
        req = AnalyzeRequest(local_path=local_map[repo_name], refresh=True)
        return analyze_repo_async(req, request)
    origin = read_origin(target)
    if not origin:
        raise HTTPException(status_code=400, detail=f"Repository '{repo_name}' has no readable origin")
    req = AnalyzeRequest(repo_url=origin, refresh=True)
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
    vector_store, ast_index = _load_indexes(repo_name)
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="query must not be empty")
    k = max(1, min(20, int(req.k or 5)))
    route = classify_query(q)
    overview = is_overview_query(q)
    channels = hybrid_search_debug(q, vector_store, ast_index, _embedder, k=k)
    return {
        "repo": repo_name,
        "query": q,
        "k": k,
        "route": route,
        "overview": overview,
        **channels,
    }


@app.get("/repos/{repo_name}/status", response_model=RepoInfo)
def repo_status(repo_name: str):
    target = _safe_repo_path(repo_name)
    if not target.exists():
        return RepoInfo(name=repo_name, analyzed=False)
    nodes, _ = _get_cached(repo_name)
    return RepoInfo(name=repo_name, analyzed=True, nodes_count=len(nodes))


def _load_query_history(req: QueryRequest) -> tuple[list[dict], list[dict]]:
    conv_id = req.conversation_id
    history = []
    if req.context_conversation_id:
        ctx = _history.get(req.context_conversation_id)
        if ctx:
            history.extend({"role": m["role"], "content": m["content"]} for m in ctx["messages"][-6:])
    if conv_id:
        conv = _history.get(conv_id)
        if conv:
            history.extend({"role": m["role"], "content": m["content"]} for m in conv["messages"][-6:])

    recall = []
    if _embedder is not None:
        seen = {(m["role"], m["content"]) for m in history}
        for cid in (req.context_conversation_id, conv_id):
            if not cid:
                continue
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


def _persist_turn(conv_id: str | None, question: str, answer: str) -> None:
    if not conv_id:
        return
    for role, text in (("user", question), ("assistant", answer)):
        mid = _history.add_message(conv_id, role, text)
        if _embedder is not None:
            try:
                _get_chat_index().add(conv_id, mid, role, text, _embedder)
            except Exception as exc:
                logger.warning("chat index failed: %s", exc)


@app.post("/repos/{repo_name}/query", response_model=QueryResponse)
def query_repo(repo_name: str, req: QueryRequest, request: Request):
    ws = _workspace_id(request)
    repo_path = _ensure_repo(repo_name)
    vector_store, ast_index = _load_indexes(repo_name)
    conv_id = req.conversation_id
    history, recall = _load_query_history(req)

    trace = {
        "repo": repo_name,
        "workspace_id": ws,
        "conversation_id": conv_id,
        "context_conversation_id": req.context_conversation_id,
        "question": req.question,
    }
    trace_id: int | None = None
    try:
        answer = process_query(req.question, str(repo_path), vector_store, ast_index, _embedder,
                               settings, history=history, recall=recall, trace=trace,
                               model=req.model)
    finally:
        try:
            trace_id = _history.add_trace(trace, workspace_id=ws)
        except Exception as exc:
            logger.warning("trace store failed: %s", exc)
    if trace.get("llm_ok", True):
        _persist_turn(conv_id, req.question, answer)
    return QueryResponse(
        answer=answer,
        repo_name=repo_name,
        conversation_id=conv_id,
        trace_id=trace_id,
        commit_sha=trace.get("commit_sha", ""),
        citations=trace.get("citations") or [],
    )


@app.post("/repos/{repo_name}/query/stream")
def query_repo_stream(repo_name: str, req: QueryRequest, request: Request):
    ws = _workspace_id(request)
    repo_path = _ensure_repo(repo_name)
    vector_store, ast_index = _load_indexes(repo_name)
    conv_id = req.conversation_id
    history, recall = _load_query_history(req)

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
                req.question, str(repo_path), vector_store, ast_index, _embedder,
                settings, history=history, recall=recall, trace=trace,
                model=req.model, cancel_event=cancel_event,
            ):
                ev_queue.put(("ev", ev))
                if cancel_event.is_set():
                    break
        except Exception as exc:
            ev_queue.put(("err", exc))
        finally:
            ev_queue.put((_SENTINEL, None))

    Thread(target=_producer, daemon=True).start()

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
                _persist_turn(conv_id, req.question, answer)

        done_payload = json.dumps({
            "type": "done",
            "status": stream_status,
            "error": stream_error,
            "repo_name": repo_name,
            "conversation_id": conv_id,
            "trace_id": trace_id,
            "commit_sha": trace.get("commit_sha", ""),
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
    _history.add_feedback(fb.model_dump(), workspace_id=_workspace_id(request))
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
    _history.delete(conv_id, workspace_id=_workspace_id(request))
    try:
        _get_chat_index().delete(conv_id)
    except Exception as exc:
        logger.warning("删除对话向量集合失败：%s", exc)
    return {"status": "deleted"}


@app.delete("/repos/{repo_name}")
def delete_repo(repo_name: str):
    target = _safe_repo_path(repo_name)
    cleanup: dict[str, str] = {"chroma": "ok", "cache": "ok", "history": "ok", "disk": "ok"}
    with _get_repo_lock(repo_name):
        with _index_lock:
            _bump_generation_locked(repo_name)
            _indexes.pop(repo_name, None)
            _cache.pop(repo_name, None)
        try:
            VectorStore(repo_name=repo_name, persist_dir=settings.chroma_persist_dir).client.delete_collection(
                f"code_nodes_{repo_name}"
            )
        except Exception as exc:
            cleanup["chroma"] = f"warning: {exc}"
            logger.warning("删除集合失败：%s", exc)
        try:
            remove_repo_cache(target, settings.repo_cache_dir)
        except Exception as exc:
            cleanup["cache"] = f"error: {exc}"
            logger.warning("清理缓存失败：%s", exc)
        try:
            conv_ids = _history.delete_by_repo(repo_name)
            for cid in conv_ids:
                _get_chat_index().delete(cid)
        except Exception as exc:
            cleanup["history"] = f"error: {exc}"
            logger.warning("清理关联对话失败：%s", exc)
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


@app.get("/repos/{repo_name}/file", response_model=FileView)
def read_repo_file(repo_name: str, path: str, start: int = 1, end: int = 0):
    repo_path = _ensure_repo(repo_name)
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
        first_line=window["first_line"],
    )


@app.get("/repos/{repo_name}/graph")
def get_graph(repo_name: str):
    _ensure_repo(repo_name)
    nodes, graph = _get_cached(repo_name)
    data = graph_data(nodes)
    data["graph"] = graph
    data["file_edges"] = file_level_edges(nodes)
    return data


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

    try:
        with PRWorktree(repo_dir, pr_info.number) as worktree:
            if diff.pr.base_sha:
                try:
                    with CommitWorktree(repo_dir, diff.pr.base_sha, label="base") as base_tree:
                        report = generate_report(diff, str(worktree), settings, base_repo_path=str(base_tree))
                except PRWorktreeError as base_exc:
                    logger.warning("无法检出 PR base SHA %s，跳过删除函数对比：%s", diff.pr.base_sha, base_exc)
                    report = generate_report(diff, str(worktree), settings, base_repo_path=None)
            else:
                report = generate_report(diff, str(worktree), settings, base_repo_path=None)
    except PRWorktreeError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to check out PR head: {exc}") from exc
    return PRResponse(**report)
