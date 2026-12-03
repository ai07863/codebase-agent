"""Two-layer concurrency & stress test suite for codebase-agent.

Layer A (Kernel Stress — Local Mock SSE Upstream, zero external jitter):
  - A1: 30 concurrent multi-workspace streaming queries + 3 consecutive real Chroma
        delta refreshes mid-flight (verifies lease refcount, zero DB lock, 0 leaks).
  - A2: 30 concurrent streaming requests aborted mid-stream at random delays
        (verifies cooperative cancellation, upstream socket close, thread/lease cleanup).
  - A3: 40 concurrent thundering-herd cold requests vs 40 concurrent hot-cache requests
        (measures cache stampede amplification and warm-cache QPS/P95).

Layer B (Live llm-gateway Pool Concurrency — Real HTTP -> codebase-agent -> llm-gateway):
  - B1: 12 concurrent real streaming queries across multiple workspaces + mid-flight
        real Chroma delta refresh, measuring real TTFT P50/P95, end-to-end latency,
        error/429 rate, citation validity, and snapshot lease cleanup.
  - B2: 10 concurrent identical cold queries (exercises llm-gateway coalesce + agent
        concurrency) followed by 10 concurrent hot-cache replays.

Usage:
    python evaluation/concurrency_load_test.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from dotenv import dotenv_values
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import agent.react_loop as rl
import retrieval.vector_store as vs_mod
import web.main as web_main
from embedding.embedder import Embedder
from web.main import app as cba_app
from web.store import ConversationStore


_DEFAULT_OUT = _ROOT / "evaluation" / "results" / "concurrency_load_latest.json"


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    return res.stdout.strip()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pct(values: list[float | int], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(len(ordered) * p)) - 1))
    return round(float(ordered[idx]), 1)


def _stats(values: list[float | int]) -> dict:
    if not values:
        return {"count": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": len(values),
        "min": round(float(min(values)), 1),
        "p50": _pct(values, 0.50),
        "p95": _pct(values, 0.95),
        "p99": _pct(values, 0.99),
        "max": round(float(max(values)), 1),
    }


@contextmanager
def _uvicorn_server(asgi_app, *, log_level: str = "warning"):
    port = _free_port()
    config = uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level=log_level)
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.perf_counter() + 15.0
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)
    else:
        server.should_exit = True
        raise RuntimeError(f"Server on {base_url} did not become ready")
    try:
        yield base_url
    finally:
        server.should_exit = True
        t.join(timeout=10.0)


def _build_mock_llm_app():
    """Local high-concurrency OpenAI-compatible mock server with controllable SSE pacing."""
    mock = FastAPI()
    state = {
        "total_calls": 0,
        "stream_calls": 0,
        "sync_calls": 0,
        "active_streams": 0,
        "peak_active_streams": 0,
        "client_disconnects": 0,
        "chunk_interval_sec": 0.06,
        "num_chunks": 22,
        "sync_delay_sec": 0.25,
        "lock": threading.Lock(),
    }

    @mock.get("/health")
    def _health():
        return {"status": "ok"}

    @mock.post("/v1/chat/completions")
    async def _completions(request: Request):
        body = await request.json()
        is_stream = bool(body.get("stream"))
        with state["lock"]:
            state["total_calls"] += 1
            if is_stream:
                state["stream_calls"] += 1
            else:
                state["sync_calls"] += 1

        if not is_stream:
            await asyncio.sleep(state["sync_delay_sec"])
            return JSONResponse({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": body.get("model", "mock-llm"),
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Mock answer grounded in internal/api/chat.go and internal/proxy/stream_router.go.",
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
            })

        async def _sse():
            with state["lock"]:
                state["active_streams"] += 1
                state["peak_active_streams"] = max(state["peak_active_streams"], state["active_streams"])
            try:
                n = state["num_chunks"]
                delay = state["chunk_interval_sec"]
                for i in range(n):
                    if await request.is_disconnected():
                        with state["lock"]:
                            state["client_disconnects"] += 1
                        return
                    payload = {
                        "id": "chatcmpl-mock-stream",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {"content": f"[tok-{i}] verified chunk from stream. "},
                            "finish_reason": None,
                        }],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    await asyncio.sleep(delay)
                end_payload = {
                    "id": "chatcmpl-mock-stream",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_payload)}\n\n"
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                with state["lock"]:
                    state["client_disconnects"] += 1
                raise
            finally:
                with state["lock"]:
                    state["active_streams"] -= 1

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return mock, state


def _resolve_gateway_token(gateway_repo: Path) -> str:
    tok = os.getenv("GATEWAY_TOKEN") or ""
    if tok:
        return tok
    env_file = gateway_repo / ".env"
    if env_file.is_file():
        return str(dotenv_values(env_file).get("GATEWAY_TOKEN") or "")
    return ""


def _fetch_gateway_usage(gateway_origin: str, token: str) -> dict:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = httpx.get(f"{gateway_origin}/v1/admin/usage", headers=headers, timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def _verify_citations_on_git(repo_dir: Path, citations: list[dict], commit_sha: str) -> tuple[int, int]:
    valid = 0
    for c in citations:
        rel = (c.get("file_path") or "").replace("\\", "/").lstrip("./")
        sha = c.get("commit_sha") or commit_sha
        start = int(c.get("start_line") or 0)
        end = int(c.get("end_line") or 0)
        if not rel or not sha or start < 1 or end < start:
            continue
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "show", f"{sha}:{rel}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        if res.returncode != 0:
            continue
        lines = res.stdout.splitlines()
        if end <= len(lines) and "\n".join(lines[start - 1 : end]).strip():
            valid += 1
    return valid, len(citations)


def _stream_one(base_url: str, repo: str, question: str, *, model: str,
                workspace: str = "default", conv_id: str | None = None,
                abort_after_chunks: int | None = None, timeout: float = 120.0) -> dict:
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    chars = 0
    done_ev: dict = {}
    err_detail = None
    http_status = 0
    aborted = False
    headers = {"X-Workspace-Id": workspace}
    body: dict = {"question": question, "model": model}
    if conv_id:
        body["conversation_id"] = conv_id
    try:
        with httpx.Client(timeout=timeout) as c:
            with c.stream("POST", f"{base_url}/repos/{repo}/query/stream", json=body, headers=headers) as r:
                http_status = r.status_code
                if http_status != 200:
                    err_detail = r.read().decode("utf-8", errors="replace")[:200]
                else:
                    for line in r.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        ev = json.loads(line[6:])
                        if ev.get("type") == "chunk" and ev.get("content"):
                            if ttft_ms is None:
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                            chunks += 1
                            chars += len(ev["content"])
                            if abort_after_chunks is not None and chunks >= abort_after_chunks:
                                aborted = True
                                break
                        elif ev.get("type") == "done":
                            done_ev = ev
                        elif ev.get("type") == "error":
                            err_detail = ev.get("detail")
    except Exception as exc:
        err_detail = f"{type(exc).__name__}: {exc}"[:200]
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "http_status": http_status,
        "ttft_ms": ttft_ms,
        "elapsed_ms": elapsed_ms,
        "chunks": chunks,
        "chars": chars,
        "aborted": aborted,
        "stream_status": done_ev.get("status"),
        "snapshot_id": done_ev.get("snapshot_id", ""),
        "commit_sha": done_ev.get("commit_sha", ""),
        "citations": done_ev.get("citations") or [],
        "error": err_detail or done_ev.get("error"),
        "workspace": workspace,
    }


def _sync_one(base_url: str, repo: str, question: str, *, model: str,
              workspace: str = "default", timeout: float = 120.0) -> dict:
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as c:
            r = c.post(
                f"{base_url}/repos/{repo}/query",
                json={"question": question, "model": model},
                headers={"X-Workspace-Id": workspace},
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if r.status_code != 200:
                return {"http_status": r.status_code, "elapsed_ms": elapsed_ms, "error": r.text[:200]}
            b = r.json()
            return {
                "http_status": 200,
                "elapsed_ms": elapsed_ms,
                "trace_id": b.get("trace_id"),
                "chars": len(b.get("answer") or ""),
                "citations": b.get("citations") or [],
                "commit_sha": b.get("commit_sha", ""),
                "snapshot_id": b.get("snapshot_id", ""),
                "error": None,
            }
    except Exception as exc:
        return {
            "http_status": 0,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "error": f"{type(exc).__name__}: {exc}"[:200],
        }


def run_concurrency_load_test(
    gateway_url: str = "http://127.0.0.1:8090/v1",
    target_repo: Path = Path("D:/study_ai/llm-gateway"),
    model: str = "deepseek-v4.1-flash",
    kernel_concurrency: int = 30,
    stampede_concurrency: int = 40,
    live_stream_concurrency: int = 12,
    live_coalesce_concurrency: int = 10,
    out_json: Path | None = _DEFAULT_OUT,
) -> dict:
    gateway_origin = gateway_url.rstrip("/")
    if gateway_origin.endswith("/v1"):
        gateway_origin = gateway_origin[:-3]
    token = _resolve_gateway_token(target_repo)

    gw_health = httpx.get(f"{gateway_origin}/healthz", timeout=5)
    gw_health.raise_for_status()
    usage_before = _fetch_gateway_usage(gateway_origin, token)
    before_record_ids = {
        r.get("id") for r in (usage_before.get("records") or []) if r.get("id") is not None
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="cba-load-"))
    report: dict = {
        "target_repo": str(target_repo),
        "gateway_url": gateway_url,
        "model": model,
        "params": {
            "kernel_concurrency": kernel_concurrency,
            "stampede_concurrency": stampede_concurrency,
            "live_stream_concurrency": live_stream_concurrency,
            "live_coalesce_concurrency": live_coalesce_concurrency,
        },
    }

    try:
        clone_dir = tmp_root / "llm-gateway"
        subprocess.run(
            ["git", "clone", "-q", str(target_repo), str(clone_dir)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        _git(clone_dir, "config", "user.email", "load@example.com")
        _git(clone_dir, "config", "user.name", "LoadTest")
        orig_health = (clone_dir / "internal" / "api" / "health.go").read_text(encoding="utf-8")

        embedder = Embedder(web_main.settings.embedding_model)
        embedder.encode(["warmup"])

        web_main.settings.api_token = ""
        web_main.settings.auth_password = ""
        web_main.settings.workspace_tokens = ""
        web_main.settings.rate_limit_per_min = 0  # Disable per-IP throttle to measure true concurrency
        web_main.settings.allow_local_repos = True
        web_main.settings.repos_dir = str(tmp_root / "repos")
        web_main.settings.repo_cache_dir = str(tmp_root / "cache")
        web_main.settings.chroma_persist_dir = str(tmp_root / "chroma")
        web_main.settings.llm_timeout = 120.0
        web_main._history = ConversationStore(str(tmp_root / "history.db"))
        web_main._embedder = embedder
        web_main._indexes.clear()
        web_main._cache.clear()
        web_main._snapshots.clear()
        web_main._handles.clear()

        class _ThreadSafeCache:
            def __init__(self):
                self._d: dict[str, str] = {}
                self._lock = threading.Lock()
            def get(self, k: str):
                with self._lock:
                    return self._d.get(k)
            def set(self, k: str, v: str, ttl: int = 86400):
                with self._lock:
                    self._d[k] = v
            def clear(self):
                with self._lock:
                    self._d.clear()

        qa_cache = _ThreadSafeCache()
        rl._open_cache = lambda _s: qa_cache

        mock_app, mock_state = _build_mock_llm_app()

        with _uvicorn_server(mock_app) as mock_url, _uvicorn_server(cba_app) as cba_url:
            # Initial cold build of real Go repo into real disk Chroma
            with httpx.Client(base_url=cba_url, timeout=180.0) as admin_c:
                r0 = admin_c.post("/repos/analyze", json={"local_path": str(clone_dir)})
                assert r0.status_code == 200, r0.text
                init_st = admin_c.get("/repos/llm-gateway/index-status").json()

            # ==============================================================
            # LAYER A: Kernel Concurrency Stress (Mock SSE Upstream)
            # ==============================================================
            web_main.settings.llm_base_url = f"{mock_url}/v1"
            web_main.settings.llm_api_key = "mock-key"
            web_main.settings.llm_model = "mock-llm"

            # --- A1: 30 Concurrent Multi-Workspace Streams + 3 Consecutive Real Refreshes ---
            qa_cache.clear()
            workspaces = [f"ws-{i % 6}" for i in range(kernel_concurrency)]
            conv_ids: list[str] = []
            with httpx.Client(base_url=cba_url, timeout=30.0) as c:
                for idx, ws in enumerate(workspaces):
                    cr = c.post(
                        "/conversations",
                        json={"repo": "llm-gateway", "title": f"load-{idx}"},
                        headers={"X-Workspace-Id": ws},
                    )
                    assert cr.status_code == 200
                    conv_ids.append(cr.json()["id"])

            refresh_logs: list[dict] = []
            a1_stop_refresh = threading.Event()

            def _refresh_storm():
                with httpx.Client(base_url=cba_url, timeout=120.0) as rc_client:
                    for round_no in range(1, 4):
                        if a1_stop_refresh.is_set():
                            break
                        time.sleep(0.12)
                        hf = clone_dir / "internal" / "api" / "health.go"
                        hf.write_text(
                            orig_health + f"\nfunc LoadRefreshRound{round_no}() int {{ return {round_no} }}\n",
                            encoding="utf-8",
                        )
                        _git(clone_dir, "commit", "-q", "-am", f"load refresh {round_no}")
                        tr0 = time.perf_counter()
                        rr = rc_client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
                        refresh_logs.append({
                            "round": round_no,
                            "http_status": rr.status_code,
                            "elapsed_ms": int((time.perf_counter() - tr0) * 1000),
                        })

            t_a1 = time.perf_counter()
            ref_thread = threading.Thread(target=_refresh_storm)
            ref_thread.start()

            a1_results: list[dict] = []
            with ThreadPoolExecutor(max_workers=kernel_concurrency) as pool:
                futs = [
                    pool.submit(
                        _stream_one, cba_url, "llm-gateway",
                        f"Explain request routing and cache behavior variant #{i}?",
                        model="mock-llm", workspace=workspaces[i], conv_id=conv_ids[i],
                    )
                    for i in range(kernel_concurrency)
                ]
                for fut in as_completed(futs):
                    a1_results.append(fut.result())

            a1_stop_refresh.set()
            ref_thread.join(timeout=60.0)
            a1_wall_ms = int((time.perf_counter() - t_a1) * 1000)

            # Give retired handles a brief moment to settle
            time.sleep(0.1)
            with web_main._index_lock:
                a1_active_handle = web_main._handles.get("llm-gateway")
                a1_ref_count = a1_active_handle.ref_count if a1_active_handle else -1
            a1_cols = vs_mod.list_repo_collections(web_main.settings.chroma_persist_dir, "llm-gateway")

            # Verify every workspace has exact persisted messages & zero cross-workspace leakage
            a1_ok_convs = 0
            for idx, cid in enumerate(conv_ids):
                got = web_main._history.get(cid, workspace_id=workspaces[idx])
                if got and len(got.get("messages") or []) == 2:
                    a1_ok_convs += 1

            a1_success = sum(1 for r in a1_results if r["http_status"] == 200 and r["stream_status"] == "completed")
            a1_snaps_seen = sorted({r["snapshot_id"] for r in a1_results if r["snapshot_id"]})

            report["layer_a_kernel_stress"] = {
                "a1_read_write_refresh_storm": {
                    "concurrency": kernel_concurrency,
                    "wall_ms": a1_wall_ms,
                    "succeeded": a1_success,
                    "failed": kernel_concurrency - a1_success,
                    "errors": [r["error"] for r in a1_results if r.get("error")][:5],
                    "ttft_ms": _stats([r["ttft_ms"] for r in a1_results if r["ttft_ms"] is not None]),
                    "elapsed_ms": _stats([r["elapsed_ms"] for r in a1_results]),
                    "distinct_snapshots_served": len(a1_snaps_seen),
                    "refreshes": refresh_logs,
                    "conversations_persisted_2_msgs": f"{a1_ok_convs}/{kernel_concurrency}",
                    "post_test_handle_ref_count": a1_ref_count,
                    "post_test_chroma_collections": len(a1_cols),
                }
            }

            # --- A2: 30 Concurrent Random Mid-Stream Client Aborts (Cancel Storm) ---
            qa_cache.clear()
            threads_before = threading.active_count()
            mock_state["client_disconnects"] = 0
            mock_state["num_chunks"] = 40
            mock_state["chunk_interval_sec"] = 0.05

            t_a2 = time.perf_counter()
            a2_results: list[dict] = []
            with ThreadPoolExecutor(max_workers=kernel_concurrency) as pool:
                futs = [
                    pool.submit(
                        _stream_one, cba_url, "llm-gateway",
                        f"Cancel storm query #{i} about internal/proxy/stream_router.go",
                        model="mock-llm", workspace="ws-cancel",
                        abort_after_chunks=random.randint(2, 6),
                    )
                    for i in range(kernel_concurrency)
                ]
                for fut in as_completed(futs):
                    a2_results.append(fut.result())
            a2_wall_ms = int((time.perf_counter() - t_a2) * 1000)

            # Wait up to 3s for producer threads and upstream streams to unwind cleanly
            deadline_a2 = time.perf_counter() + 3.0
            while time.perf_counter() < deadline_a2:
                with web_main._index_lock:
                    rc_now = web_main._handles["llm-gateway"].ref_count if "llm-gateway" in web_main._handles else 0
                if rc_now == 0 and mock_state["active_streams"] == 0:
                    break
                time.sleep(0.05)

            with web_main._index_lock:
                a2_ref_count = web_main._handles["llm-gateway"].ref_count if "llm-gateway" in web_main._handles else -1
            threads_after = threading.active_count()
            # Probe normal request after cancel storm to verify server health
            a2_probe = _sync_one(cba_url, "llm-gateway", "post-cancel health check", model="mock-llm")

            report["layer_a_kernel_stress"]["a2_cancel_storm"] = {
                "concurrency": kernel_concurrency,
                "wall_ms": a2_wall_ms,
                "aborted_clients": sum(1 for r in a2_results if r["aborted"]),
                "server_active_mock_streams_after": mock_state["active_streams"],
                "post_test_handle_ref_count": a2_ref_count,
                "threads_before": threads_before,
                "threads_after": threads_after,
                "thread_delta": threads_after - threads_before,
                "post_storm_probe_http": a2_probe["http_status"],
            }

            # --- A3: 40 Concurrent Cold Cache Stampede vs 40 Concurrent Hot Cache ---
            qa_cache.clear()
            mock_state["total_calls"] = 0
            mock_state["sync_delay_sec"] = 0.25
            hot_q = "How does internal/budget/budget.go enforce monthly budget limits?"

            t_cold = time.perf_counter()
            with ThreadPoolExecutor(max_workers=stampede_concurrency) as pool:
                cold_res = list(pool.map(
                    lambda _: _sync_one(cba_url, "llm-gateway", hot_q, model="mock-llm", workspace="ws-herd"),
                    range(stampede_concurrency),
                ))
            cold_wall_ms = int((time.perf_counter() - t_cold) * 1000)
            cold_upstream_calls = mock_state["total_calls"]

            mock_state["total_calls"] = 0
            t_warm = time.perf_counter()
            with ThreadPoolExecutor(max_workers=stampede_concurrency) as pool:
                warm_res = list(pool.map(
                    lambda _: _sync_one(cba_url, "llm-gateway", hot_q, model="mock-llm", workspace="ws-herd"),
                    range(stampede_concurrency),
                ))
            warm_wall_ms = int((time.perf_counter() - t_warm) * 1000)
            warm_upstream_calls = mock_state["total_calls"]

            report["layer_a_kernel_stress"]["a3_cache_stampede_vs_warm"] = {
                "concurrency": stampede_concurrency,
                "cold_burst": {
                    "wall_ms": cold_wall_ms,
                    "succeeded": sum(1 for r in cold_res if r["http_status"] == 200),
                    "upstream_llm_calls": cold_upstream_calls,
                    "elapsed_ms": _stats([r["elapsed_ms"] for r in cold_res]),
                },
                "warm_cache_burst": {
                    "wall_ms": warm_wall_ms,
                    "succeeded": sum(1 for r in warm_res if r["http_status"] == 200),
                    "upstream_llm_calls": warm_upstream_calls,
                    "qps": round(stampede_concurrency / max(0.001, warm_wall_ms / 1000.0), 1),
                    "elapsed_ms": _stats([r["elapsed_ms"] for r in warm_res]),
                },
            }

            # ==============================================================
            # LAYER B: Real llm-gateway Account Pool Concurrency Load Test
            # ==============================================================
            # Reset clone_dir to clean original HEAD and switch backend to real llm-gateway
            _git(clone_dir, "reset", "--hard", _git(target_repo, "rev-parse", "HEAD"))
            with httpx.Client(base_url=cba_url, timeout=180.0) as admin_c:
                r_rst = admin_c.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
                assert r_rst.status_code == 200
                live_sha = _git(clone_dir, "rev-parse", "HEAD")

            web_main.settings.llm_base_url = gateway_url
            web_main.settings.llm_api_key = token or "dummy"
            web_main.settings.llm_model = model
            qa_cache.clear()

            # --- B1: 12 Concurrent Real Streaming Queries + Mid-Flight Real Refresh ---
            live_questions = [
                "简述 internal/api/router.go 中间件与路由装配顺序。",
                "internal/proxy/stream_router.go 如何处理首帧超时与故障转移？",
                "internal/proxy/stream_breaker.go 熔断器状态机是如何冷却和探测恢复的？",
                "internal/cache/exact.go 和 internal/cache/semantic.go 如何生成键与判定命中？",
                "internal/api/flight.go 并发请求合并（coalesce）是如何避免缓存击穿的？",
                "internal/budget/budget.go 在预算接近上限和超出上限时分别做什么？",
            ]
            b1_prompts = [f"{live_questions[i % len(live_questions)]}（并发批次#{i + 1}，请简要回答）" for i in range(live_stream_concurrency)]

            b1_first_chunk_ev = threading.Event()
            b1_refresh_done_ev = threading.Event()
            b1_refresh_info: dict = {}

            def _b1_bg_refresh():
                if not b1_first_chunk_ev.wait(timeout=60.0):
                    return
                hf = clone_dir / "internal" / "api" / "health.go"
                hf.write_text(orig_health + "\n// live pool concurrency refresh marker\n", encoding="utf-8")
                _git(clone_dir, "commit", "-q", "-am", "live b1 mid-flight refresh")
                t_r0 = time.perf_counter()
                with httpx.Client(base_url=cba_url, timeout=120.0) as rc_client:
                    rr = rc_client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
                t_r1 = time.perf_counter()
                b1_refresh_info.update({
                    "http_status": rr.status_code,
                    "elapsed_ms": int((t_r1 - t_r0) * 1000),
                    "finished_at": t_r1,
                })
                b1_refresh_done_ev.set()

            def _b1_stream_worker(idx: int) -> dict:
                res = _stream_one(
                    cba_url, "llm-gateway", b1_prompts[idx],
                    model=model, workspace=f"live-ws-{idx % 4}", timeout=180.0,
                )
                return res

            # Trigger background refresh 3.5s after burst launch (right in the middle of active streaming)
            t_b1 = time.perf_counter()
            b1_timer = threading.Timer(3.5, b1_first_chunk_ev.set)
            b1_timer.start()
            b1_ref_t = threading.Thread(target=_b1_bg_refresh)
            b1_ref_t.start()

            b1_results: list[dict] = []
            with ThreadPoolExecutor(max_workers=live_stream_concurrency) as pool:
                futs = [pool.submit(_b1_stream_worker, i) for i in range(live_stream_concurrency)]
                for fut in as_completed(futs):
                    r = fut.result()
                    if r.get("ttft_ms") is not None:
                        b1_first_chunk_ev.set()
                    b1_results.append(r)

            b1_timer.cancel()
            b1_first_chunk_ev.set()
            b1_ref_t.join(timeout=60.0)
            b1_wall_ms = int((time.perf_counter() - t_b1) * 1000)

            b1_ok = [r for r in b1_results if r["http_status"] == 200 and r["stream_status"] == "completed"]
            b1_cites_valid = 0
            b1_cites_total = 0
            for r in b1_ok:
                v, tot = _verify_citations_on_git(clone_dir, r["citations"], r["commit_sha"] or live_sha)
                b1_cites_valid += v
                b1_cites_total += tot
            time.sleep(0.1)
            with web_main._index_lock:
                b1_ref_count = web_main._handles["llm-gateway"].ref_count if "llm-gateway" in web_main._handles else -1
            b1_cols = vs_mod.list_repo_collections(web_main.settings.chroma_persist_dir, "llm-gateway")

            # --- B2: 10 Concurrent Identical Cold Queries -> Real llm-gateway Coalesce + Hot Replay ---
            qa_cache.clear()
            usage_before_b2 = _fetch_gateway_usage(gateway_origin, token)
            b2_before_ids = {
                r.get("id") for r in (usage_before_b2.get("records") or []) if r.get("id") is not None
            }
            b2_question = "请用3句话说明 internal/pricing/pricing.go 如何实现分时计价与价格热更新。"
            t_b2_cold = time.perf_counter()
            with ThreadPoolExecutor(max_workers=live_coalesce_concurrency) as pool:
                b2_cold_res = list(pool.map(
                    lambda _: _sync_one(cba_url, "llm-gateway", b2_question, model=model, workspace="live-coalesce", timeout=180.0),
                    range(live_coalesce_concurrency),
                ))
            b2_cold_wall_ms = int((time.perf_counter() - t_b2_cold) * 1000)
            b2_cold_traces = web_main._history.recent_traces(limit=live_coalesce_concurrency, workspace_id="live-coalesce")
            b2_cold_cached = sum(1 for tr in b2_cold_traces if tr.get("cached"))
            usage_after_b2_cold = _fetch_gateway_usage(gateway_origin, token)
            b2_cold_gateway_records = [
                r for r in (usage_after_b2_cold.get("records") or [])
                if r.get("id") is not None and r.get("id") not in b2_before_ids
            ]

            t_b2_warm = time.perf_counter()
            with ThreadPoolExecutor(max_workers=live_coalesce_concurrency) as pool:
                b2_warm_res = list(pool.map(
                    lambda _: _sync_one(cba_url, "llm-gateway", b2_question, model=model, workspace="live-coalesce", timeout=60.0),
                    range(live_coalesce_concurrency),
                ))
            b2_warm_wall_ms = int((time.perf_counter() - t_b2_warm) * 1000)

            usage_after = _fetch_gateway_usage(gateway_origin, token)
            records_after = usage_after.get("records") or []
            delta_records = [
                r for r in records_after
                if r.get("id") is not None and r.get("id") not in before_record_ids
            ]
            provider_counts: dict[str, int] = {}
            for r in delta_records:
                p = str(r.get("provider") or "unknown")
                provider_counts[p] = provider_counts.get(p, 0) + 1
            cost_before = float(usage_before.get("month_cost") or 0.0)
            cost_after = float(usage_after.get("month_cost") or 0.0)

            report["layer_b_live_gateway_load"] = {
                "b1_concurrent_live_streams_with_refresh": {
                    "concurrency": live_stream_concurrency,
                    "wall_ms": b1_wall_ms,
                    "succeeded": len(b1_ok),
                    "failed": live_stream_concurrency - len(b1_ok),
                    "success_rate": round(len(b1_ok) / live_stream_concurrency, 4),
                    "errors": [r["error"] for r in b1_results if r.get("error")][:6],
                    "ttft_ms": _stats([r["ttft_ms"] for r in b1_ok if r["ttft_ms"] is not None]),
                    "elapsed_ms": _stats([r["elapsed_ms"] for r in b1_ok]),
                    "total_output_chars": sum(r["chars"] for r in b1_ok),
                    "aggregate_chars_per_sec": round(sum(r["chars"] for r in b1_ok) / max(0.001, b1_wall_ms / 1000.0), 1),
                    "citations_valid": b1_cites_valid,
                    "citations_total": b1_cites_total,
                    "mid_flight_refresh": {
                        "http_status": b1_refresh_info.get("http_status"),
                        "elapsed_ms": b1_refresh_info.get("elapsed_ms"),
                    },
                    "post_test_handle_ref_count": b1_ref_count,
                    "post_test_chroma_collections": len(b1_cols),
                },
                "b2_identical_query_burst": {
                    "concurrency": live_coalesce_concurrency,
                    "cold_burst": {
                        "wall_ms": b2_cold_wall_ms,
                        "succeeded": sum(1 for r in b2_cold_res if r["http_status"] == 200),
                        "coalesced_or_cached_traces": b2_cold_cached,
                        "gateway_records_added": len(b2_cold_gateway_records),
                        "errors": [r["error"] for r in b2_cold_res if r.get("error")][:4],
                        "elapsed_ms": _stats([r["elapsed_ms"] for r in b2_cold_res if r["http_status"] == 200]),
                    },
                    "warm_agent_cache_burst": {
                        "wall_ms": b2_warm_wall_ms,
                        "succeeded": sum(1 for r in b2_warm_res if r["http_status"] == 200),
                        "qps": round(live_coalesce_concurrency / max(0.001, b2_warm_wall_ms / 1000.0), 1),
                        "elapsed_ms": _stats([r["elapsed_ms"] for r in b2_warm_res if r["http_status"] == 200]),
                    },
                },
                "llm_gateway_usage_delta": {
                    "records_added": len(delta_records),
                    "provider_breakdown": provider_counts,
                    "delta_cache_hits": sum(1 for r in delta_records if r.get("cache_hit")),
                    "delta_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in delta_records),
                    "delta_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in delta_records),
                    "delta_cost_usd": round(max(0.0, cost_after - cost_before), 6),
                    "month_saved_after": usage_after.get("month_saved"),
                },
            }

            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            return report
    finally:
        try:
            web_main._history.close()
        except Exception:
            pass
        vs_mod._CLIENTS.clear()
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-layer concurrency & stress test for codebase-agent")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--target-repo", default="D:/study_ai/llm-gateway")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--kernel-concurrency", type=int, default=30)
    parser.add_argument("--stampede-concurrency", type=int, default=40)
    parser.add_argument("--live-stream-concurrency", type=int, default=12)
    parser.add_argument("--live-coalesce-concurrency", type=int, default=10)
    parser.add_argument("--out", default=str(_DEFAULT_OUT))
    args = parser.parse_args()
    out_path = Path(args.out) if args.out else None
    result = run_concurrency_load_test(
        gateway_url=args.gateway_url,
        target_repo=Path(args.target_repo),
        model=args.model,
        kernel_concurrency=args.kernel_concurrency,
        stampede_concurrency=args.stampede_concurrency,
        live_stream_concurrency=args.live_stream_concurrency,
        live_coalesce_concurrency=args.live_coalesce_concurrency,
        out_json=out_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
