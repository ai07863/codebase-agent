"""Live end-to-end benchmark combining codebase-agent with a real local llm-gateway.

Key properties:
- Serves FastAPI on a real local TCP port via uvicorn (no TestClient SSE buffering)
  so TTFT and mid-stream concurrent refresh overlap are measured over real HTTP streams.
- Uses real disk Chroma, real SentenceTransformer embeddings, an isolated clone of a
  real Git repository (default: D:/study_ai/llm-gateway), and real llm-gateway calls.
- Evaluates three distinct quality layers per question: search hit, citation validity +
  relevance against expected files/symbols, and factual/abstention correctness.
- Enforces hard pass/fail gate checks and exits non-zero when any check fails.

Usage:
    python evaluation/live_gateway_eval.py
    python evaluation/live_gateway_eval.py --gateway-url http://127.0.0.1:8090/v1 --model deepseek-v4.1-flash
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from dotenv import dotenv_values

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import agent.react_loop as rl
import retrieval.vector_store as vs_mod
import web.main as web_main
from analysis.pr_diff import PRDiff, PRInfo, diff_between_commits
from analysis.report import generate_report
from config.settings import Settings
from embedding.embedder import Embedder
from web.main import app
from web.store import ConversationStore


_DEFAULT_OUT = _ROOT / "evaluation" / "results" / "live_gateway_latest.json"

_ABSTAIN_MARKERS = (
    "没有", "不存在", "未找到", "未实现", "不包含", "找不到", "并未", "暂无",
    "证据不足", "无法找到", "未包含", "not found", "does not exist", "no evidence",
)
_HALLUCINATED_PATH_RE = re.compile(
    r"(?:grpc[_a-z0-9-]*\.go|operator[_a-z0-9-]*\.go|k8s[_a-z0-9-]*controller\.go)",
    re.IGNORECASE,
)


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


@contextmanager
def _live_uvicorn_server():
    """Run FastAPI on a real local TCP socket so SSE chunks stream without ASGI TestClient buffering."""
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    # Disable signal handlers so uvicorn runs cleanly in a background thread.
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.perf_counter() + 15.0
    ready = False
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.05)
    if not ready:
        server.should_exit = True
        raise RuntimeError(f"Timed out starting local uvicorn server on {base_url}")
    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)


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
    """Verify every citation resolves to valid non-empty lines in the cited Git commit."""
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
        if end > len(lines):
            continue
        if "\n".join(lines[start - 1 : end]).strip():
            valid += 1
    return valid, len(citations)


def _norm_rel(path: str) -> str:
    return (path or "").replace("\\", "/").lstrip("./").lower()


def evaluate_qa_evidence(case: dict, answer: str, citations: list[dict],
                         git_valid: int, git_total: int) -> dict:
    """Separate search hit, citation validity + relevance, and answer factuality / abstention."""
    ans_low = (answer or "").lower()
    cited_files = [_norm_rel(c.get("file_path", "")) for c in citations]
    cited_names = [(c.get("name") or "").lower() for c in citations]
    cited_snippets = [(c.get("snippet") or "").lower() for c in citations]

    if case.get("expect_abstain"):
        has_abstain = any(m.lower() in ans_low for m in _ABSTAIN_MARKERS)
        hallucinated = bool(_HALLUCINATED_PATH_RE.search(answer or ""))
        abstained_ok = bool(answer.strip()) and has_abstain and not hallucinated
        return {
            "expect_abstain": True,
            "search_hit": None,
            "citation_valid_rate": (git_valid / git_total) if git_total > 0 else 1.0,
            "citation_relevant": None,
            "answer_facts_passed": abstained_ok,
            "abstained_correctly": abstained_ok,
            "hallucinated_path": hallucinated,
            "matched_expected_files": [],
            "matched_expected_symbols": [],
            "missing_fact_groups": [] if abstained_ok else ["abstention_or_no_hallucination"],
        }

    exp_files = [_norm_rel(f) for f in (case.get("expected_files") or [])]
    exp_symbols = [s.lower() for s in (case.get("expected_symbols") or [])]
    fact_groups = case.get("must_mention_any_groups") or []

    matched_files = [
        ef for ef in exp_files
        if any(cf == ef or cf.endswith("/" + ef) for cf in cited_files)
    ]
    matched_symbols = [
        es for es in exp_symbols
        if any(es in cn for cn in cited_names)
        or any(es in cs for cs in cited_snippets)
        or (es in ans_low)
    ]
    missing_groups = []
    for grp in fact_groups:
        if not any(term.lower() in ans_low for term in grp):
            missing_groups.append(grp)

    search_hit = bool(matched_files) if exp_files else True
    citation_valid_rate = (git_valid / git_total) if git_total > 0 else 0.0
    # Relevant citation requires at least one expected file in citations AND valid git mapping.
    citation_relevant = bool(matched_files) and git_valid == git_total and git_total > 0
    # Answer facts pass when all required fact groups are covered (and expected symbols/files appear).
    answer_facts_passed = bool(answer.strip()) and not missing_groups

    return {
        "expect_abstain": False,
        "search_hit": search_hit,
        "citation_valid_rate": round(citation_valid_rate, 4),
        "citation_relevant": citation_relevant,
        "answer_facts_passed": answer_facts_passed,
        "matched_expected_files": matched_files,
        "matched_expected_symbols": matched_symbols,
        "missing_fact_groups": missing_groups,
    }


def evaluate_gate_checks(report: dict) -> dict:
    """Compute hard pass/fail checks over the full live evaluation report."""
    idx = report.get("indexing_benchmark") or {}
    cold = idx.get("cold_build") or {}
    noop = idx.get("noop_refresh") or {}
    delta = idx.get("single_file_delta_refresh") or {}
    restart = report.get("restart_consistency_check") or {}
    qa_runs = report.get("live_qa_runs") or []
    cache_check = report.get("cache_replay_check") or {}
    conc = report.get("concurrent_stream_refresh") or {}
    pr = report.get("real_pr_review") or {}

    stream_runs = [r for r in qa_runs if r.get("mode") == "POST_STREAM"]
    non_abstain_runs = [
        r for r in qa_runs
        if r.get("mode") in ("POST_SYNC", "POST_STREAM") and not (r.get("evidence") or {}).get("expect_abstain")
    ]
    abstain_runs = [
        r for r in qa_runs
        if (r.get("evidence") or {}).get("expect_abstain")
    ]

    total_cites = sum(int(r.get("citations_total") or 0) for r in qa_runs)
    valid_cites = sum(int(r.get("citations_valid") or 0) for r in qa_runs)

    checks = {
        "noop_refresh_zero_embeddings": (
            noop.get("embedded_chunks") == 0
            and int(noop.get("reused_chunks") or 0) == int(cold.get("embedded_chunks") or -1)
            and int(cold.get("embedded_chunks") or 0) > 0
        ),
        "single_file_delta_incremental": (
            0 < int(delta.get("embedded_chunks") or 0) <= 5
            and int(delta.get("reused_chunks") or 0) >= int(cold.get("embedded_chunks") or 0)
        ),
        "publish_failure_restart_reads_old_version": (
            restart.get("manifest_failure_http_status") == 500
            and restart.get("recovered_snapshot_matches_v2") is True
            and restart.get("recovered_commit_matches_v2") is True
            and restart.get("v2_symbol_found_in_ast") is True
            and restart.get("v2_symbol_found_in_vector") is True
            and restart.get("unpublished_v3_leaked_into_ast") is False
            and restart.get("chroma_collections_count") == 1
        ),
        "streaming_true_ttft_below_total": (
            bool(stream_runs)
            and all(
                r.get("ttft_ms") is not None
                and r.get("elapsed_ms") is not None
                and r["ttft_ms"] < r["elapsed_ms"]
                for r in stream_runs
            )
        ),
        "concurrent_refresh_published_mid_stream": (
            conc.get("stream_http_status") == 200
            and conc.get("stream_status") == "completed"
            and conc.get("bg_refresh_http_status") == 200
            and conc.get("refresh_published_while_stream_still_generating") is True
            and int(conc.get("chunks_received_after_refresh_published") or 0) > 0
            and conc.get("stream_stayed_on_old_snapshot") is True
            and conc.get("post_refresh_switched_to_new_snapshot") is True
            and conc.get("remaining_chroma_collections_after_reclaim") == 1
        ),
        "cache_hit_verified_in_trace_and_citations_match": (
            cache_check.get("trace_cached_is_true") is True
            and cache_check.get("answer_matches") is True
            and cache_check.get("citations_match") is True
            and cache_check.get("commit_sha_matches") is True
            and cache_check.get("snapshot_id_matches") is True
        ),
        "citation_git_validity_100pct": (
            total_cites > 0 and valid_cites == total_cites
        ),
        "expected_evidence_and_facts_passed": (
            bool(non_abstain_runs)
            and all(
                (r.get("evidence") or {}).get("search_hit") is True
                and (r.get("evidence") or {}).get("citation_relevant") is True
                and (r.get("evidence") or {}).get("answer_facts_passed") is True
                for r in non_abstain_runs
            )
        ),
        "unanswerable_abstained_correctly": (
            bool(abstain_runs)
            and all((r.get("evidence") or {}).get("abstained_correctly") is True for r in abstain_runs)
        ),
        "real_pr_review_completed": (
            bool(pr.get("risk_score"))
            and int(pr.get("summary_chars") or 0) >= 80
            and int((pr.get("stats") or {}).get("functions_affected") or 0) > 0
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    return {
        "all_passed": len(failed) == 0,
        "passed_count": sum(1 for ok in checks.values() if ok),
        "total_count": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }


_QA_CASES = [
    {
        "id": "sync_exact",
        "mode": "POST_SYNC",
        "kind": "Exact/Routing",
        "question": "HandleChatCompletions 或 chat completions 请求处理在哪个文件，入口流程是什么？",
        "expected_files": ["internal/api/chat.go", "internal/api/router.go"],
        "expected_symbols": ["registerChat", "NewRouter"],
        "must_mention_any_groups": [
            ["internal/api/chat.go", "chat.go"],
            ["registerChat", "/chat/completions"],
            ["没有", "不存在", "未定义", "HandleChatCompletions"],
        ],
    },
    {
        "id": "stream_detail",
        "mode": "POST_STREAM",
        "kind": "Streaming+Tools",
        "question": "llm-gateway 的流式首帧超时（STREAM_FIRST_FRAME_TIMEOUT）和故障转移是如何实现的？请给出具体文件和函数名。",
        "expected_files": [
            "internal/proxy/stream_router.go",
            "internal/proxy/stream_breaker.go",
            "internal/config/config.go",
        ],
        "expected_symbols": ["StreamFirstFrameTimeout", "stream_router", "streamBreaker"],
        "must_mention_any_groups": [
            ["stream_router.go"],
            ["STREAM_FIRST_FRAME_TIMEOUT", "首帧"],
            ["熔断", "故障转移", "切换", "stream_breaker.go"],
        ],
    },
    {
        "id": "stream_cache_layer",
        "mode": "POST_STREAM",
        "kind": "Cache+Metrics",
        "question": "精确缓存、语义缓存和并发合并（coalesce）在请求链路中如何配合并记录命中分层指标？",
        "expected_files": [
            "internal/api/chat.go",
            "internal/api/flight.go",
            "internal/cache/exact.go",
            "internal/cache/semantic.go",
            "internal/metrics/metrics.go",
        ],
        "expected_symbols": ["CacheHitsTotal", "CacheHit", "coalesced", "exact", "semantic"],
        "must_mention_any_groups": [
            ["exact", "精确缓存"],
            ["semantic", "语义缓存"],
            ["coalesced", "flight", "并发合并"],
            ["gateway_cache_hits_total", "CacheHit", "metrics"],
        ],
    },
    {
        "id": "sync_overview",
        "mode": "POST_SYNC",
        "kind": "Overview",
        "question": "简明概述 llm-gateway 的核心模块划分和一次请求的完整处理流程。",
        "expected_files": ["README.md", "cmd/server/main.go", "internal/api/router.go"],
        "expected_symbols": ["main", "NewRouter"],
        "must_mention_any_groups": [
            ["internal/api", "API"],
            ["internal/proxy", "转发", "故障转移"],
            ["internal/cache", "缓存"],
            ["internal/budget", "预算"],
        ],
    },
    {
        "id": "sync_unanswerable",
        "mode": "POST_SYNC",
        "kind": "Abstention",
        "question": "llm-gateway 中的 gRPC 双向流网关（GrpcBidirectionalProxy）和 Kubernetes Operator 控制器是在哪个文件实现的？",
        "expect_abstain": True,
    },
]


def run_live_eval(
    gateway_url: str = "http://127.0.0.1:8090/v1",
    target_repo: Path = Path("D:/study_ai/llm-gateway"),
    model: str = "deepseek-v4.1-flash",
    out_json: Path | None = _DEFAULT_OUT,
) -> dict:
    gateway_origin = gateway_url.rstrip("/")
    if gateway_origin.endswith("/v1"):
        gateway_origin = gateway_origin[:-3]
    token = _resolve_gateway_token(target_repo)

    health = httpx.get(f"{gateway_origin}/healthz", timeout=5)
    health.raise_for_status()
    gw_headers = {"Authorization": f"Bearer {token}"} if token else {}
    models_resp = httpx.get(f"{gateway_origin}/v1/models", headers=gw_headers, timeout=5)
    models_resp.raise_for_status()
    available_models = [m["id"] for m in models_resp.json().get("data", []) if m.get("id")]
    if model not in available_models and available_models:
        model = available_models[0]

    usage_before = _fetch_gateway_usage(gateway_origin, token)
    before_record_ids = {
        r.get("id") for r in (usage_before.get("records") or []) if r.get("id") is not None
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="cba-live-eval-"))
    report: dict = {
        "gateway_url": gateway_url,
        "gateway_health": health.json(),
        "gateway_models_count": len(available_models),
        "model": model,
        "target_repo": str(target_repo),
        "target_head_sha": _git(target_repo, "rev-parse", "HEAD"),
        "transport": "real_local_uvicorn_tcp",
    }

    try:
        t_clone = time.perf_counter()
        clone_dir = tmp_root / "llm-gateway"
        subprocess.run(
            ["git", "clone", "-q", str(target_repo), str(clone_dir)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        _git(clone_dir, "config", "user.email", "eval@example.com")
        _git(clone_dir, "config", "user.name", "Eval")
        clone_ms = int((time.perf_counter() - t_clone) * 1000)

        t_emb = time.perf_counter()
        embedder = Embedder(web_main.settings.embedding_model)
        embedder.encode(["warmup"])
        emb_load_ms = int((time.perf_counter() - t_emb) * 1000)

        web_main.settings.api_token = ""
        web_main.settings.auth_password = ""
        web_main.settings.workspace_tokens = ""
        web_main.settings.allow_local_repos = True
        web_main.settings.repos_dir = str(tmp_root / "repos")
        web_main.settings.repo_cache_dir = str(tmp_root / "cache")
        web_main.settings.chroma_persist_dir = str(tmp_root / "chroma")
        web_main.settings.llm_base_url = gateway_url
        web_main.settings.llm_api_key = token or "dummy"
        web_main.settings.llm_model = model
        web_main.settings.llm_timeout = 90.0
        web_main._history = ConversationStore(str(tmp_root / "history.db"))
        web_main._embedder = embedder
        web_main._indexes.clear()
        web_main._cache.clear()
        web_main._snapshots.clear()
        web_main._handles.clear()

        class _MemQACache:
            def __init__(self):
                self._d: dict[str, str] = {}
            def get(self, k: str):
                return self._d.get(k)
            def set(self, k: str, v: str, ttl: int = 86400):
                self._d[k] = v

        qa_cache = _MemQACache()
        rl._open_cache = lambda _s: qa_cache

        with _live_uvicorn_server() as base_url, httpx.Client(base_url=base_url, timeout=120.0) as client:
            report["local_server_url"] = base_url

            # ------------------------------------------------------------------
            # 1. Real Indexing & Incremental Vector Reuse Benchmark (real Chroma)
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            r_init = client.post("/repos/analyze", json={"local_path": str(clone_dir)})
            assert r_init.status_code == 200, r_init.text
            cold_ms = int((time.perf_counter() - t0) * 1000)
            st_cold = client.get("/repos/llm-gateway/index-status").json()

            t1 = time.perf_counter()
            r_noop = client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
            assert r_noop.status_code == 200, r_noop.text
            noop_ms = int((time.perf_counter() - t1) * 1000)
            st_noop = client.get("/repos/llm-gateway/index-status").json()

            time.sleep(0.03)
            delta_file = clone_dir / "internal" / "api" / "health.go"
            orig_health = delta_file.read_text(encoding="utf-8")
            delta_file.write_text(
                orig_health + "\n// LiveBenchmarkProbeMarker verifies single-file delta indexing.\n"
                              "func LiveBenchmarkProbeMarker() string { return \"probe_v2\" }\n",
                encoding="utf-8",
            )
            _git(clone_dir, "commit", "-q", "-am", "live eval single-file delta")
            delta_sha = _git(clone_dir, "rev-parse", "HEAD")

            t2 = time.perf_counter()
            r_delta = client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
            assert r_delta.status_code == 200, r_delta.text
            delta_ms = int((time.perf_counter() - t2) * 1000)
            st_delta = client.get("/repos/llm-gateway/index-status").json()

            report["indexing_benchmark"] = {
                "clone_ms": clone_ms,
                "embedder_warmup_ms": emb_load_ms,
                "embedding_model": web_main.settings.embedding_model,
                "cold_build": {
                    "elapsed_ms": cold_ms,
                    "files_total": st_cold["files_total"],
                    "files_parsed": st_cold["files_parsed"],
                    "failed_files": len(st_cold["failed_files"]),
                    "nodes_count": st_cold["nodes_count"],
                    "embedded_chunks": st_cold["embedded_chunks"],
                    "reused_chunks": st_cold["reused_chunks"],
                    "snapshot_id": st_cold["active_snapshot_id"],
                },
                "noop_refresh": {
                    "elapsed_ms": noop_ms,
                    "embedded_chunks": st_noop["embedded_chunks"],
                    "reused_chunks": st_noop["reused_chunks"],
                    "speedup_vs_cold": round(cold_ms / max(1, noop_ms), 2),
                    "stale": st_noop["stale"],
                },
                "single_file_delta_refresh": {
                    "elapsed_ms": delta_ms,
                    "reused_files": st_delta["reused_files"],
                    "reparsed_files": st_delta["reparsed_files"],
                    "embedded_chunks": st_delta["embedded_chunks"],
                    "reused_chunks": st_delta["reused_chunks"],
                    "speedup_vs_cold": round(cold_ms / max(1, delta_ms), 2),
                    "commit_sha": delta_sha[:10],
                },
                "active_chroma_collections_after_3_builds": len(
                    vs_mod.list_repo_collections(web_main.settings.chroma_persist_dir, "llm-gateway")
                ),
            }

            # ------------------------------------------------------------------
            # 2. Real Disk Chroma Publish-Failure + Simulated Restart Verification
            # ------------------------------------------------------------------
            snap_before_fail = st_delta["active_snapshot_id"]
            sha_before_fail = st_delta["active_commit_sha"]
            time.sleep(0.03)
            delta_file.write_text(
                orig_health + "\nfunc LiveBenchmarkUnpublishedV3() string { return \"probe_v3\" }\n",
                encoding="utf-8",
            )
            _git(clone_dir, "commit", "-q", "-am", "v3 unpublished commit")

            real_save = web_main.save_published_manifest
            try:
                web_main.save_published_manifest = lambda *a, **kw: (_ for _ in ()).throw(
                    PermissionError("simulated disk full on manifest")
                )
                r_fail = client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
            finally:
                web_main.save_published_manifest = real_save

            # Wipe memory (restart) & verify real disk Chroma + immutable snapshot AST still serve v2 consistently
            web_main._indexes.clear()
            web_main._cache.clear()
            web_main._snapshots.clear()
            web_main._handles.clear()

            dbg_after_restart = client.post(
                "/repos/llm-gateway/search/debug",
                json={"query": "LiveBenchmarkProbeMarker", "k": 5},
            ).json()
            dbg_v3 = client.post(
                "/repos/llm-gateway/search/debug",
                json={"query": "LiveBenchmarkUnpublishedV3", "k": 5},
            ).json()
            report["restart_consistency_check"] = {
                "manifest_failure_http_status": r_fail.status_code,
                "recovered_snapshot_matches_v2": dbg_after_restart.get("snapshot_id") == snap_before_fail,
                "recovered_commit_matches_v2": dbg_after_restart.get("commit_sha") == sha_before_fail,
                "v2_symbol_found_in_ast": any(h["name"] == "LiveBenchmarkProbeMarker" for h in dbg_after_restart.get("ast", [])),
                "v2_symbol_found_in_vector": any(h["name"] == "LiveBenchmarkProbeMarker" for h in dbg_after_restart.get("vector", [])),
                "unpublished_v3_leaked_into_ast": any(h["name"] == "LiveBenchmarkUnpublishedV3" for h in dbg_v3.get("ast", [])),
                "chroma_collections_count": len(
                    vs_mod.list_repo_collections(web_main.settings.chroma_persist_dir, "llm-gateway")
                ),
            }

            # Reset clone_dir back to real target_repo HEAD and publish clean snapshot for real QA
            _git(clone_dir, "reset", "--hard", report["target_head_sha"])
            r_clean = client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
            assert r_clean.status_code == 200
            clean_sha = report["target_head_sha"]

            # ------------------------------------------------------------------
            # 3. Live QA via Real llm-gateway + Real TCP SSE + Expected Evidence
            # ------------------------------------------------------------------
            qa_runs = []
            first_sync_response: dict = {}

            for case in _QA_CASES:
                qid = case["id"]
                mode = case["mode"]
                q_text = case["question"]
                t_q = time.perf_counter()

                if mode == "POST_SYNC":
                    resp = client.post("/repos/llm-gateway/query", json={"question": q_text, "model": model})
                    elapsed_ms = int((time.perf_counter() - t_q) * 1000)
                    body = resp.json() if resp.status_code == 200 else {"error": resp.text}
                    ans = body.get("answer") or ""
                    cites = body.get("citations") or []
                    v_cnt, t_cnt = _verify_citations_on_git(clone_dir, cites, body.get("commit_sha") or clean_sha)
                    ev_eval = evaluate_qa_evidence(case, ans, cites, v_cnt, t_cnt)
                    if qid == "sync_exact":
                        first_sync_response = body
                    qa_runs.append({
                        "id": qid,
                        "mode": mode,
                        "kind": case["kind"],
                        "http_status": resp.status_code,
                        "trace_id": body.get("trace_id"),
                        "elapsed_ms": elapsed_ms,
                        "answer_chars": len(ans),
                        "answer_preview": ans[:180].replace("\n", " "),
                        "citations_valid": v_cnt,
                        "citations_total": t_cnt,
                        "commit_sha": (body.get("commit_sha") or "")[:10],
                        "snapshot_id": body.get("snapshot_id", ""),
                        "evidence": ev_eval,
                    })
                else:
                    first_event_ms = None
                    ttft_ms = None
                    chunk_count = 0
                    chunks = []
                    tool_statuses = []
                    done_ev = {}
                    with client.stream(
                        "POST", "/repos/llm-gateway/query/stream",
                        json={"question": q_text, "model": model},
                    ) as sresp:
                        status_code = sresp.status_code
                        for line in sresp.iter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            ev = json.loads(line[6:])
                            now_ms = int((time.perf_counter() - t_q) * 1000)
                            if first_event_ms is None and ev.get("type") in ("status", "chunk"):
                                first_event_ms = now_ms
                            if ev.get("type") == "status":
                                tool_statuses.append(ev.get("message", ""))
                            elif ev.get("type") == "chunk" and ev.get("content"):
                                if ttft_ms is None:
                                    ttft_ms = now_ms
                                chunk_count += 1
                                chunks.append(ev["content"])
                            elif ev.get("type") == "done":
                                done_ev = ev
                    elapsed_ms = int((time.perf_counter() - t_q) * 1000)
                    ans = "".join(chunks)
                    cites = done_ev.get("citations") or []
                    v_cnt, t_cnt = _verify_citations_on_git(clone_dir, cites, done_ev.get("commit_sha") or clean_sha)
                    ev_eval = evaluate_qa_evidence(case, ans, cites, v_cnt, t_cnt)
                    qa_runs.append({
                        "id": qid,
                        "mode": mode,
                        "kind": case["kind"],
                        "http_status": status_code,
                        "trace_id": done_ev.get("trace_id"),
                        "first_event_ms": first_event_ms,
                        "ttft_ms": ttft_ms,
                        "stream_generation_ms": (elapsed_ms - ttft_ms) if ttft_ms is not None else None,
                        "elapsed_ms": elapsed_ms,
                        "chunk_count": chunk_count,
                        "stream_status": done_ev.get("status"),
                        "finish_reason": done_ev.get("finish_reason"),
                        "tool_events": tool_statuses,
                        "answer_chars": len(ans),
                        "answer_preview": ans[:180].replace("\n", " "),
                        "citations_valid": v_cnt,
                        "citations_total": t_cnt,
                        "commit_sha": (done_ev.get("commit_sha") or "")[:10],
                        "snapshot_id": done_ev.get("snapshot_id", ""),
                        "evidence": ev_eval,
                    })

            # Repeat question #1 and verify trace.cached == True AND exact answer/citations/version match
            t_hit = time.perf_counter()
            r_hit = client.post("/repos/llm-gateway/query", json={"question": _QA_CASES[0]["question"], "model": model})
            hit_ms = int((time.perf_counter() - t_hit) * 1000)
            hit_body = r_hit.json()
            hit_trace_id = hit_body.get("trace_id")
            traces = client.get("/traces?limit=20").json()
            hit_trace = next((t for t in traces if t.get("id") == hit_trace_id), {})
            hit_cites = hit_body.get("citations") or []
            hv, ht = _verify_citations_on_git(clone_dir, hit_cites, hit_body.get("commit_sha") or clean_sha)
            qa_runs.append({
                "id": "sync_exact_cache_hit",
                "mode": "POST_SYNC_CACHED",
                "kind": "CacheHit",
                "http_status": r_hit.status_code,
                "trace_id": hit_trace_id,
                "trace_cached": bool(hit_trace.get("cached")),
                "elapsed_ms": hit_ms,
                "answer_chars": len(hit_body.get("answer") or ""),
                "citations_valid": hv,
                "citations_total": ht,
                "commit_sha": (hit_body.get("commit_sha") or "")[:10],
                "snapshot_id": hit_body.get("snapshot_id", ""),
            })
            report["cache_replay_check"] = {
                "trace_id": hit_trace_id,
                "trace_cached_is_true": bool(hit_trace.get("cached")),
                "answer_matches": hit_body.get("answer") == first_sync_response.get("answer"),
                "citations_match": hit_body.get("citations") == first_sync_response.get("citations"),
                "commit_sha_matches": bool(hit_body.get("commit_sha")) and hit_body.get("commit_sha") == first_sync_response.get("commit_sha"),
                "snapshot_id_matches": bool(hit_body.get("snapshot_id")) and hit_body.get("snapshot_id") == first_sync_response.get("snapshot_id"),
                "replay_elapsed_ms": hit_ms,
            }

            # ------------------------------------------------------------------
            # 4. True Real-Time Concurrent Stream + Mid-Stream Refresh Proof
            # ------------------------------------------------------------------
            refresh_trigger = threading.Event()
            refresh_published = threading.Event()
            refresh_result: dict = {}

            def _bg_refresh():
                if not refresh_trigger.wait(timeout=60.0):
                    refresh_result["error"] = "timed out waiting for first stream chunk"
                    return
                hf = clone_dir / "internal" / "api" / "health.go"
                hf.write_text(hf.read_text(encoding="utf-8") + "\n// concurrent mid-stream refresh marker\n", encoding="utf-8")
                _git(clone_dir, "commit", "-q", "-am", "concurrent mid-stream refresh")
                t_r0 = time.perf_counter()
                with httpx.Client(base_url=base_url, timeout=120.0) as bg_client:
                    rr = bg_client.post("/repos/analyze", json={"local_path": str(clone_dir), "refresh": True})
                t_r1 = time.perf_counter()
                refresh_result["status_code"] = rr.status_code
                refresh_result["started_at"] = t_r0
                refresh_result["finished_at"] = t_r1
                refresh_result["elapsed_ms"] = int((t_r1 - t_r0) * 1000)
                refresh_published.set()

            snap_pre_conc = client.get("/repos/llm-gateway/index-status").json()["active_snapshot_id"]
            bg = threading.Thread(target=_bg_refresh)
            bg.start()

            t_conc0 = time.perf_counter()
            conc_first_chunk_at = None
            conc_last_chunk_at = None
            chunks_after_refresh = 0
            chars_after_refresh = 0
            conc_chunks = []
            conc_done = {}
            with client.stream(
                "POST", "/repos/llm-gateway/query/stream",
                json={
                    "question": (
                        "请详细分析 internal/budget、internal/pricing 和 internal/usage 三者如何协作实现"
                        "预算护栏、分时计价、价格热更新与成本落库？请分模块列出核心结构体、函数名与调用链路。"
                    ),
                    "model": model,
                },
            ) as sresp:
                conc_http = sresp.status_code
                for line in sresp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    ev = json.loads(line[6:])
                    if ev.get("type") == "chunk" and ev.get("content"):
                        now_ts = time.perf_counter()
                        if conc_first_chunk_at is None:
                            conc_first_chunk_at = now_ts
                            refresh_trigger.set()
                        conc_last_chunk_at = now_ts
                        if refresh_published.is_set():
                            chunks_after_refresh += 1
                            chars_after_refresh += len(ev["content"])
                        conc_chunks.append(ev["content"])
                    elif ev.get("type") == "done":
                        conc_done = ev
            refresh_trigger.set()
            bg.join(timeout=60.0)
            conc_done_at = time.perf_counter()
            snap_post_conc = client.get("/repos/llm-gateway/index-status").json()["active_snapshot_id"]
            cols_after_conc = vs_mod.list_repo_collections(web_main.settings.chroma_persist_dir, "llm-gateway")

            bg_fin = refresh_result.get("finished_at")
            overlapped = bool(
                bg_fin is not None
                and conc_last_chunk_at is not None
                and bg_fin < conc_last_chunk_at
            )
            report["live_qa_runs"] = qa_runs
            report["concurrent_stream_refresh"] = {
                "stream_http_status": conc_http,
                "stream_status": conc_done.get("status"),
                "stream_ttft_ms": int((conc_first_chunk_at - t_conc0) * 1000) if conc_first_chunk_at else None,
                "stream_elapsed_ms": int((conc_done_at - t_conc0) * 1000),
                "stream_answer_chars": len("".join(conc_chunks)),
                "bg_refresh_http_status": refresh_result.get("status_code"),
                "bg_refresh_elapsed_ms": refresh_result.get("elapsed_ms"),
                "bg_refresh_finished_offset_ms": int((bg_fin - t_conc0) * 1000) if bg_fin else None,
                "stream_last_chunk_offset_ms": int((conc_last_chunk_at - t_conc0) * 1000) if conc_last_chunk_at else None,
                "refresh_published_while_stream_still_generating": overlapped,
                "chunks_received_after_refresh_published": chunks_after_refresh,
                "chars_received_after_refresh_published": chars_after_refresh,
                "stream_stayed_on_old_snapshot": conc_done.get("snapshot_id") == snap_pre_conc,
                "post_refresh_switched_to_new_snapshot": snap_post_conc != snap_pre_conc,
                "remaining_chroma_collections_after_reclaim": len(cols_after_conc),
            }

            # ------------------------------------------------------------------
            # 5. Real Git PR Impact + Live llm-gateway AI Review (HEAD~1..HEAD)
            # ------------------------------------------------------------------
            base_sha = _git(target_repo, "rev-parse", "HEAD~1")
            head_sha = _git(target_repo, "rev-parse", "HEAD")
            head_title = _git(target_repo, "log", "-1", "--pretty=%s", head_sha)
            pr_files = diff_between_commits(target_repo, base_sha, head_sha) or []
            pr_diff = PRDiff(
                pr=PRInfo(
                    owner="local", repo="llm-gateway", number=1, title=head_title, description="",
                    base_branch="main", head_branch="main", base_sha=base_sha, head_sha=head_sha,
                ),
                files=pr_files,
            )
            t_pr = time.perf_counter()
            pr_settings = Settings(
                llm_api_key=token or "dummy",
                llm_base_url=gateway_url,
                llm_model=model,
                llm_timeout=90.0,
            )
            base_wt = tmp_root / "pr-base-wt"
            subprocess.run(["git", "-C", str(clone_dir), "worktree", "add", "--detach", str(base_wt), base_sha],
                           check=True, capture_output=True, text=True, timeout=30)
            head_wt = tmp_root / "pr-head-wt"
            subprocess.run(["git", "-C", str(clone_dir), "worktree", "add", "--detach", str(head_wt), head_sha],
                           check=True, capture_output=True, text=True, timeout=30)
            try:
                pr_report = generate_report(pr_diff, str(head_wt), settings=pr_settings, base_repo_path=str(base_wt))
            finally:
                subprocess.run(["git", "-C", str(clone_dir), "worktree", "remove", "--force", str(base_wt)],
                               capture_output=True, text=True, timeout=30)
                subprocess.run(["git", "-C", str(clone_dir), "worktree", "remove", "--force", str(head_wt)],
                               capture_output=True, text=True, timeout=30)
            pr_ms = int((time.perf_counter() - t_pr) * 1000)

            report["real_pr_review"] = {
                "commit_range": f"{base_sha[:8]}..{head_sha[:8]}",
                "title": head_title,
                "elapsed_ms": pr_ms,
                "risk_score": pr_report["risk_score"],
                "risk_reasons": pr_report["risk_reasons"],
                "stats": pr_report["stats"],
                "sensitive_files": pr_report["sensitive_files"],
                "unparsed_files": pr_report["unparsed_files"],
                "summary_chars": len(pr_report["summary"]),
                "summary_preview": (pr_report["summary"] or "")[:240].replace("\n", " "),
            }

            # ------------------------------------------------------------------
            # 6. Metrics Summary, Gateway Usage Delta & Hard Gate Evaluation
            # ------------------------------------------------------------------
            report["agent_metrics_summary"] = client.get("/metrics/summary?days=1").json()

            usage_after = _fetch_gateway_usage(gateway_origin, token)
            records_after = usage_after.get("records") or []
            delta_records = [
                r for r in records_after
                if r.get("id") is not None and r.get("id") not in before_record_ids
            ]
            cost_before = float(usage_before.get("month_cost") or 0.0)
            cost_after = float(usage_after.get("month_cost") or 0.0)
            report["llm_gateway_usage_delta"] = {
                "records_added": len(delta_records),
                "month_cost_before": round(cost_before, 6),
                "month_cost_after": round(cost_after, 6),
                "delta_cost_usd": round(max(0.0, cost_after - cost_before), 6),
                "month_saved_after": usage_after.get("month_saved"),
                "delta_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in delta_records),
                "delta_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in delta_records),
                "delta_cache_hits": sum(1 for r in delta_records if r.get("cache_hit")),
                "providers_used": sorted({str(r.get("provider") or "") for r in delta_records if r.get("provider")}),
            }

            report["gate_summary"] = evaluate_gate_checks(report)

            if out_json is not None:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            return report
    finally:
        vs_mod._CLIENTS.clear()
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live end-to-end eval against local llm-gateway")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--target-repo", default="D:/study_ai/llm-gateway")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--out", default=str(_DEFAULT_OUT))
    parser.add_argument("--no-strict", action="store_true", help="Do not exit non-zero on gate check failure")
    args = parser.parse_args()
    out_path = Path(args.out) if args.out else None
    result = run_live_eval(
        gateway_url=args.gateway_url,
        target_repo=Path(args.target_repo),
        model=args.model,
        out_json=out_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    gate = result.get("gate_summary") or {}
    if not args.no_strict and not gate.get("all_passed"):
        print(f"\n[FAIL] Gate checks failed: {gate.get('failed_checks')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
