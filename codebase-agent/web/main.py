import base64
import json
import logging
import secrets
import shutil
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from threading import Lock, Thread
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from config.settings import Settings
from code_parser.ast_parser import parse_repo
from code_parser.repo_cache import parse_repo_cached, remove_repo_cache
from code_parser.relationship import build_call_graph, graph_data, file_level_edges
from embedding.embedder import Embedder
from retrieval.vector_store import VectorStore
from retrieval.ast_index import ASTIndex
from retrieval.chat_index import ChatIndex
from agent.react_loop import process_query, process_query_stream
from web.models import (
    AnalyzeRequest, AnalyzeResponse, QueryRequest, QueryResponse, RepoInfo,
    PRRequest, PRResponse, FileView, Conversation, ConversationInfo, CreateConversationRequest,
    FeedbackRequest,
)
from web.files import resolve_repo_file, slice_lines
from web.validation import (
    RepoValidationError, origin_matches, parse_repo_url, read_origin, repo_path, validate_ref,
    validate_repo_name,
)
from web.store import ConversationStore
from analysis.report import generate_report
from analysis.pr_diff import fetch_pr_diff, parse_github_url
from analysis.pr_checkout import PRWorktree, PRWorktreeError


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
_repo_locks_guard = Lock()
_repo_locks: dict[str, Lock] = {}
_tasks_lock = Lock()
_tasks: dict[str, dict] = {}
_MAX_TASKS = 100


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


def _safe_repo_path(repo_name: str) -> Path:
    try:
        return repo_path(settings.repos_dir, repo_name)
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


def _load_indexes(repo_name: str):
    with _index_lock:
        if repo_name in _indexes:
            _indexes[repo_name] = _indexes.pop(repo_name)
            return _indexes[repo_name]
        cached = _cache.get(repo_name)
    # Reuse nodes already parsed for the graph; only embed once, outside the lock.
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
        _indexes.setdefault(repo_name, (vector_store, ast_index))
        _cache.setdefault(repo_name, (nodes, graph))
        _evict_locked()
        return _indexes[repo_name]


def _get_cached(repo_name: str):
    with _index_lock:
        if repo_name in _cache:
            return _cache[repo_name]
    nodes = _parse_nodes(repo_name)
    with _index_lock:
        _cache.setdefault(repo_name, (nodes, build_call_graph(nodes)))
        return _cache[repo_name]


def _store_index(repo_name: str, nodes: list, vector_store: VectorStore, ast_index: ASTIndex) -> None:
    with _index_lock:
        _indexes[repo_name] = (vector_store, ast_index)
        _cache[repo_name] = (nodes, build_call_graph(nodes))
        _evict_locked()


@app.get("/health")
def health():
    return {"status": "ok"}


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
                with _index_lock:
                    _indexes.pop(repo_name, None)
                    _cache.pop(repo_name, None)
        else:
            cmd = ["git", "clone", "--depth", "1"]
            if branch:
                cmd.extend(["--branch", branch])
            cmd.extend(["--", req.repo_url, str(repo_dir)])
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if result.returncode != 0:
                raise HTTPException(status_code=400, detail=f"Clone failed: {result.stderr}")

        nodes, vector_store, ast_index = _load_nodes_and_index(repo_name)
        _store_index(repo_name, nodes, vector_store, ast_index)

    return AnalyzeResponse(repo_name=repo_name, nodes_count=len(nodes), status="analyzed")


@app.post("/repos/analyze", response_model=AnalyzeResponse)
def analyze_repo(req: AnalyzeRequest):
    return _analyze_repo_sync(req)


def _run_analyze_task(task_id: str, req: AnalyzeRequest) -> None:
    with _tasks_lock:
        if task_id in _tasks:
            _tasks[task_id]["status"] = "running"
    try:
        res = _analyze_repo_sync(req)
        with _tasks_lock:
            if task_id in _tasks:
                _tasks[task_id].update({
                    "status": "done",
                    "result": res.model_dump(),
                    "finished_at": time.time(),
                })
    except HTTPException as exc:
        with _tasks_lock:
            if task_id in _tasks:
                _tasks[task_id].update({
                    "status": "failed",
                    "error": str(exc.detail),
                    "status_code": exc.status_code,
                    "finished_at": time.time(),
                })
    except Exception as exc:
        with _tasks_lock:
            if task_id in _tasks:
                _tasks[task_id].update({
                    "status": "failed",
                    "error": str(exc),
                    "status_code": 500,
                    "finished_at": time.time(),
                })


@app.post("/repos/analyze/async")
def analyze_repo_async(req: AnalyzeRequest):
    try:
        repo_name = parse_repo_url(req.repo_url, allowed_hosts=_allowed_hosts())
        validate_ref(req.branch)
    except RepoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    task_id = uuid.uuid4().hex
    with _tasks_lock:
        while len(_tasks) >= _MAX_TASKS:
            oldest = next(iter(_tasks))
            _tasks.pop(oldest, None)
        _tasks[task_id] = {
            "task_id": task_id,
            "repo_name": repo_name,
            "status": "queued",
            "created_at": time.time(),
            "result": None,
            "error": None,
        }
    Thread(target=_run_analyze_task, args=(task_id, req), daemon=True).start()
    return {"task_id": task_id, "repo_name": repo_name, "status": "queued"}


@app.get("/tasks/{task_id}")
def get_task(task_id: str):
    with _tasks_lock:
        task = _tasks.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return dict(task)


@app.post("/repos/{repo_name}/refresh")
def refresh_repo_async(repo_name: str):
    target = _ensure_repo(repo_name)
    origin = read_origin(target)
    if not origin:
        raise HTTPException(status_code=400, detail=f"Repository '{repo_name}' has no readable origin")
    req = AnalyzeRequest(repo_url=origin, refresh=True)
    return analyze_repo_async(req)


@app.get("/repos", response_model=list[RepoInfo])
def list_repos():
    repos_dir = Path(settings.repos_dir)
    if not repos_dir.exists():
        return []
    with _index_lock:
        known_counts = {name: len(nodes) for name, (nodes, _) in _cache.items()}
    results = []
    for d in repos_dir.iterdir():
        if not d.is_dir():
            continue
        try:
            name = validate_repo_name(d.name)
        except RepoValidationError:
            continue
        results.append(RepoInfo(name=name, analyzed=True, nodes_count=known_counts.get(name)))
    return results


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
def query_repo(repo_name: str, req: QueryRequest):
    repo_path = _ensure_repo(repo_name)
    vector_store, ast_index = _load_indexes(repo_name)
    conv_id = req.conversation_id
    history, recall = _load_query_history(req)

    trace = {
        "repo": repo_name,
        "conversation_id": conv_id,
        "context_conversation_id": req.context_conversation_id,
        "question": req.question,
    }
    trace_id: int | None = None
    try:
        answer = process_query(req.question, str(repo_path), vector_store, ast_index, _embedder,
                               settings, history=history, recall=recall, trace=trace)
    finally:
        try:
            trace_id = _history.add_trace(trace)
        except Exception as exc:
            logger.warning("trace store failed: %s", exc)
    _persist_turn(conv_id, req.question, answer)
    return QueryResponse(answer=answer, repo_name=repo_name, conversation_id=conv_id, trace_id=trace_id)


@app.post("/repos/{repo_name}/query/stream")
def query_repo_stream(repo_name: str, req: QueryRequest):
    repo_path = _ensure_repo(repo_name)
    vector_store, ast_index = _load_indexes(repo_name)
    conv_id = req.conversation_id
    history, recall = _load_query_history(req)

    trace = {
        "repo": repo_name,
        "conversation_id": conv_id,
        "context_conversation_id": req.context_conversation_id,
        "question": req.question,
    }

    def event_gen():
        collected: list[str] = []
        trace_id: int | None = None
        try:
            for chunk in process_query_stream(
                req.question, str(repo_path), vector_store, ast_index, _embedder,
                settings, history=history, recall=recall, trace=trace,
            ):
                collected.append(chunk)
                payload = json.dumps({"type": "chunk", "content": chunk}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
        except Exception as exc:
            err_payload = json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False)
            yield f"data: {err_payload}\n\n"
        finally:
            try:
                trace_id = _history.add_trace(trace)
            except Exception as exc:
                logger.warning("trace store failed: %s", exc)
            answer = "".join(collected)
            if answer:
                _persist_turn(conv_id, req.question, answer)
        done_payload = json.dumps({
            "type": "done",
            "repo_name": repo_name,
            "conversation_id": conv_id,
            "trace_id": trace_id,
        }, ensure_ascii=False)
        yield f"data: {done_payload}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/conversations", response_model=list[ConversationInfo])
def list_conversations():
    return _history.list()


@app.get("/traces")
def list_traces(limit: int = 50):
    return _history.recent_traces(limit)


@app.post("/feedback")
def submit_feedback(fb: FeedbackRequest):
    if fb.rating not in (-1, 1):
        raise HTTPException(status_code=400, detail="rating must be 1 or -1")
    _history.add_feedback(fb.model_dump())
    return {"ok": True}


@app.get("/metrics/summary")
def metrics_summary(days: int = 7):
    m = _history.metrics_summary(days)
    budget = settings.llm_budget_usd
    m["budget_usd"] = budget
    m["budget_used_pct"] = round(m["cost_total"] / budget, 4) if budget > 0 else None
    return m


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
def metrics_prometheus(days: int = 7):
    m = _history.metrics_summary(days)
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
def create_conversation(req: CreateConversationRequest):
    conv_id = _history.create(req.repo, req.title)
    return _history.get(conv_id)


@app.get("/conversations/{conv_id}", response_model=Conversation)
def get_conversation(conv_id: str):
    conv = _history.get(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: str):
    _history.delete(conv_id)
    try:
        _get_chat_index().delete(conv_id)
    except Exception as exc:
        logger.warning("删除对话向量集合失败：%s", exc)
    return {"status": "deleted"}


@app.delete("/repos/{repo_name}")
def delete_repo(repo_name: str):
    target = _safe_repo_path(repo_name)
    with _get_repo_lock(repo_name):
        with _index_lock:
            _indexes.pop(repo_name, None)
            _cache.pop(repo_name, None)
        try:
            VectorStore(repo_name=repo_name, persist_dir=settings.chroma_persist_dir).client.delete_collection(
                f"code_nodes_{repo_name}"
            )
        except Exception as exc:
            logger.warning("删除集合失败：%s", exc)
        remove_repo_cache(target, settings.repo_cache_dir)
        try:
            conv_ids = _history.delete_by_repo(repo_name)
            for cid in conv_ids:
                _get_chat_index().delete(cid)
        except Exception as exc:
            logger.warning("清理关联对话失败：%s", exc)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    return {"status": "deleted", "repo": repo_name}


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
            report = generate_report(diff, str(worktree), settings, base_repo_path=str(repo_dir))
    except PRWorktreeError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to check out PR head: {exc}") from exc
    return PRResponse(**report)
