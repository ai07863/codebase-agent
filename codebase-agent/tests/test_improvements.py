"""Tests covering security, reliability, retrieval quality, PR impact, and streaming upgrades."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent.react_loop import (
    _build_context,
    _expand_followup_query,
    _fence_lang,
    _run_react_chat,
    _trim_history,
    process_query,
)
from agent.router import classify_query
from analysis.impact import analyze_impact
from analysis.pr_diff import ChangedFile, PRDiff, PRInfo
from analysis.report import _build_diff_excerpt
from cache.redis_cache import get_shared_cache, mark_cache_failed, reset_cache_circuit
from code_parser.ast_parser import CodeNode, parse_repo
from code_parser.relationship import file_level_edges, find_callers_for_node
from config.settings import Settings
from retrieval.ast_index import ASTIndex
from retrieval.bm25_index import BM25Index
from retrieval.vector_store import SearchResult, VectorStore
from scripts.check_alerts import _auth_headers
from scripts.weekly_review import build_report
import web.main as web_main
from web.main import app
from web.store import ConversationStore
from web.validation import RepoValidationError, parse_repo_url


def test_ast_parser_uses_posix_paths_decorators_class_and_readme(tmp_path: Path):
    pkg = tmp_path / "pkg" / "sub"
    pkg.mkdir(parents=True)
    (pkg / "routes.py").write_text(
        "import os\n\n"
        "@app.get('/items')\n"
        "def list_items():\n"
        "    return []\n\n"
        "class OrderService:\n"
        "    def submit(self):\n"
        "        return list_items()\n",
        encoding="utf-8",
    )
    (tmp_path / "config_only.py").write_text("API_VERSION = 'v2'\nTIMEOUT = 30\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo App\nSet LLM_API_KEY in .env\n", encoding="utf-8")

    nodes = parse_repo(str(tmp_path))
    by_name = {n.name: n for n in nodes}

    assert "list_items" in by_name
    assert by_name["list_items"].file_path == "pkg/sub/routes.py"
    assert "\\" not in by_name["list_items"].file_path
    assert "@app.get('/items')" in by_name["list_items"].signature
    assert "import os" in by_name["list_items"].imports

    assert by_name["submit"].parent_class == "OrderService"
    assert "config_only" in by_name and by_name["config_only"].type == "module"
    assert "README" in by_name and by_name["README"].type == "doc"


def test_router_recognizes_chinese_exact_queries():
    assert classify_query("parse_repo 在哪定义的？") == "exact"
    assert classify_query("SessionManager 位于哪个文件") == "exact"
    assert classify_query("这个项目的限流逻辑是怎么实现的") == "semantic"


def test_ast_index_extracts_tokens_and_ranks_exact_first():
    nodes = [
        CodeNode("a:get_user_profile:1", "function", "get_user_profile", "a.py", 1, 5, "def get_user_profile():", ""),
        CodeNode("b:get_user:1", "function", "get_user", "b.py", 1, 5, "def get_user():", ""),
        CodeNode("c:save:1", "method", "save", "c.py", 1, 5, "def save(self):", "", parent_class="OrderRepo"),
    ]
    idx = ASTIndex(nodes)
    hits = idx.search_by_name("请问 get_user 在哪里实现的？")
    assert hits
    assert hits[0].name == "get_user"
    assert hits[0].score > hits[1].score

    qualified = idx.search_by_name("OrderRepo.save 怎么用")
    assert qualified and qualified[0].node_id == "c:save:1"


def test_bm25_matches_file_path_terms():
    nodes = [
        CodeNode("a:check:1", "function", "check", "auth/middleware.py", 1, 3, "def check():", ""),
        CodeNode("b:check:1", "function", "check", "billing/invoice.py", 1, 3, "def check():", ""),
    ]
    res = BM25Index(nodes).search("auth middleware", k=1)
    assert res and res[0].file_path == "auth/middleware.py"


def test_vector_store_batches_encode_and_upsert(monkeypatch):
    import retrieval.vector_store as vs_mod

    monkeypatch.setattr(vs_mod, "_EMBED_BATCH_SIZE", 2)
    monkeypatch.setattr(vs_mod, "_CHROMA_BATCH_SIZE", 2)

    encode_sizes = []
    upsert_sizes = []

    class _FakeCollection:
        def __init__(self):
            self.stored = {"stale#0": {}}

        def get(self, ids=None, include=None):
            if ids is None:
                return {"ids": list(self.stored.keys()), "metadatas": list(self.stored.values())}
            found_ids = [i for i in ids if i in self.stored]
            return {"ids": found_ids, "metadatas": [self.stored[i] for i in found_ids]}

        def upsert(self, ids, embeddings, metadatas):
            upsert_sizes.append(len(ids))
            for i, m in zip(ids, metadatas):
                self.stored[i] = m

        def delete(self, ids):
            for i in ids:
                self.stored.pop(i, None)

    class _FakeEmbedder:
        model_name = "test"

        def encode(self, texts):
            encode_sizes.append(len(texts))
            return [[0.1, 0.2] for _ in texts]

    vs = VectorStore.__new__(VectorStore)
    vs.collection = _FakeCollection()
    nodes = [
        CodeNode(f"f.py:fn{i}:1", "function", f"fn{i}", "f.py", 1, 2, f"def fn{i}():", "", body="pass")
        for i in range(5)
    ]
    vs.add(nodes, _FakeEmbedder())
    assert encode_sizes == [2, 2, 1]
    assert upsert_sizes == [2, 2, 1]
    assert "stale#0" not in vs.collection.stored


def test_redis_circuit_breaker_skips_after_failure():
    reset_cache_circuit()
    try:
        c1 = get_shared_cache("127.0.0.1", 6399)
        assert c1 is not None
        mark_cache_failed(c1, cooldown=30.0)
        assert get_shared_cache("127.0.0.1", 6399) is None
    finally:
        reset_cache_circuit()


def test_react_loop_helpers_fence_followup_context_and_tools(tmp_path: Path):
    assert _fence_lang("pkg/server.go") == "go"
    assert _fence_lang("app/main.ts") == "typescript"

    history = [
        {"role": "user", "content": "parse_repo 是怎么工作的？"},
        {"role": "assistant", "content": "parse_repo 会调用 _traverse 解析语法树。"},
    ]
    expanded = _expand_followup_query("它怎么处理错误？", history)
    assert "parse_repo" in expanded

    long_history = [{"role": "user", "content": "x" * 3000} for _ in range(5)]
    trimmed = _trim_history(long_history, max_chars=7000)
    assert len(trimmed) == 2

    (tmp_path / "srv.go").write_text("func Handle() {\n\thelper()\n}\n", encoding="utf-8")
    nodes = [
        CodeNode("srv.go:Handle:1", "function", "Handle", "srv.go", 1, 3, "func Handle()", "", calls=["helper"]),
        CodeNode("srv.go:helper:5", "function", "helper", "srv.go", 5, 7, "func helper()", "", calls=[]),
    ]
    idx = ASTIndex(nodes)
    ctx = _build_context(
        [SearchResult("srv.go:Handle:1", "Handle", "srv.go", 1, 3, 1.0)],
        str(tmp_path),
        ast_index=idx,
    )
    assert "```go" in ctx
    assert "Calls: helper" in ctx

    # Test multi-step tool calling loop with a fake client
    calls = {"n": 0}

    class _FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        tc = SimpleNamespace(
                            id="call_1",
                            function=SimpleNamespace(name="find_callers", arguments='{"symbol": "helper"}'),
                        )
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))],
                            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                        )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Handle 调用了 helper。", tool_calls=None))],
                        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=30),
                    )

    class _EmptyVS:
        def search(self, query, embedder, k=5):
            return []

    answer, p_tok, c_tok, tool_n = _run_react_chat(
        _FakeClient(), "gpt-test", [{"role": "user", "content": "who calls helper?"}],
        str(tmp_path), _EmptyVS(), idx, None,
    )
    assert "Handle" in answer
    assert p_tok == 250 and c_tok == 50 and tool_n == 1


def test_relationship_disambiguates_generic_names_and_imports():
    nodes = [
        CodeNode("a.py:get:1", "method", "get", "a.py", 1, 3, "def get():", "", parent_class="CacheA"),
        CodeNode("b.py:get:1", "method", "get", "b.py", 1, 3, "def get():", "", parent_class="CacheB"),
        CodeNode("c.py:use_a:1", "function", "use_a", "c.py", 1, 5, "def use_a():", "", calls=["get"], imports=["from a import CacheA"]),
        CodeNode("d.py:unrelated:1", "function", "unrelated", "d.py", 1, 5, "def unrelated():", "", calls=["get"], imports=[]),
    ]
    callers_a = find_callers_for_node(nodes, nodes[0])
    assert [c.name for c in callers_a] == ["use_a"]
    edges = file_level_edges(nodes)
    assert {"source": "c.py", "target": "a.py", "count": 1} in edges
    assert not any(e["source"] == "d.py" for e in edges)


def test_pr_impact_detects_subdir_and_deleted_functions_and_diff_excerpt(tmp_path: Path):
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    (base_dir / "pkg").mkdir(parents=True)
    (head_dir / "pkg").mkdir(parents=True)

    (base_dir / "pkg" / "core.py").write_text(
        "def keep():\n    return 1\n\ndef obsolete():\n    return 2\n",
        encoding="utf-8",
    )
    (head_dir / "pkg" / "core.py").write_text(
        "def keep():\n    return 42\n",
        encoding="utf-8",
    )
    (head_dir / "pkg" / "caller.py").write_text(
        "from pkg.core import keep, obsolete\n\ndef entry():\n    return keep() + obsolete()\n",
        encoding="utf-8",
    )

    patch = "@@ -1,5 +1,2 @@\n def keep():\n-    return 1\n+    return 42\n-def obsolete():\n-    return 2\n"
    diff = PRDiff(
        pr=PRInfo("o", "r", 1, "Update core", "", "main", "feat"),
        files=[ChangedFile("pkg/core.py", 1, 3, patch, "modified")],
    )
    impact = analyze_impact(diff, str(head_dir), base_repo_path=str(base_dir))
    assert "keep" in impact["changed_functions"]
    assert "obsolete" in impact["deleted_functions"]
    assert any("entry" in c for c in impact["impacted_callers"]["obsolete"])
    excerpt = _build_diff_excerpt(diff)
    assert "+    return 42" in excerpt


def test_validation_blocks_ssrf_and_enforces_allowed_hosts():
    for bad in (
        "http://127.0.0.1/a/b",
        "http://localhost/a/b",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/org/repo",
        "http://192.168.1.1/org/repo",
        "https://service.internal/org/repo",
    ):
        with pytest.raises(RepoValidationError):
            parse_repo_url(bad)

    assert parse_repo_url("https://github.com/psf/requests", allowed_hosts={"github.com"}) == "requests"
    with pytest.raises(RepoValidationError):
        parse_repo_url("https://gitlab.com/org/repo", allowed_hosts={"github.com"})


def test_trace_id_and_weekly_review_and_alert_auth(tmp_path: Path):
    store = ConversationStore(str(tmp_path / "h.db"))
    cid = store.create("demo", "q")
    tid = store.add_trace({
        "repo": "demo",
        "conversation_id": cid,
        "question": "where is login?",
        "route": "exact",
        "retrieved": [{"name": "login", "file_path": "auth/login.py", "file": "auth/login.py", "score": 0.9}],
        "llm_ok": True,
        "llm_latency_ms": 120,
    })
    assert tid > 0
    store.add_feedback({
        "repo": "demo",
        "conversation_id": cid,
        "trace_id": tid,
        "question": "where is login?",
        "rating": -1,
        "comment": "missed edge case",
    })
    traces = store.recent_traces(10)
    fbs = [{"repo": "demo", "conversation_id": cid, "trace_id": tid, "question": "where is login?", "rating": -1, "comment": "missed edge case", "ts": traces[0]["ts"]}]
    md = build_report(traces, fbs, 7)
    assert "auth/login.py" in md
    assert "missed edge case" in md

    assert _auth_headers(token="tok")["X-API-Token"] == "tok"
    assert _auth_headers(user="u", password="p")["Authorization"].startswith("Basic ")


def test_web_async_analyze_and_stream_query(monkeypatch, tmp_path: Path):
    client = TestClient(app)
    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path / "repos"))
    monkeypatch.setattr(web_main.settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(web_main, "_history", ConversationStore(str(tmp_path / "history.db")))
    monkeypatch.setattr(web_main, "_embedder", None)

    # Async analyze rejects SSRF upfront
    bad = client.post("/repos/analyze/async", json={"repo_url": "http://127.0.0.1/a/b"})
    assert bad.status_code == 400

    # Async analyze runs task and exposes result via /tasks/{id}
    monkeypatch.setattr(
        web_main,
        "_analyze_repo_sync",
        lambda req: web_main.AnalyzeResponse(repo_name="requests", nodes_count=42, status="analyzed"),
    )
    resp = client.post("/repos/analyze/async", json={"repo_url": "https://github.com/psf/requests"})
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]
    for _ in range(30):
        st = client.get(f"/tasks/{task_id}").json()
        if st["status"] == "done":
            break
        time.sleep(0.02)
    assert st["status"] == "done"
    assert st["result"]["nodes_count"] == 42

    # Stream query emits chunk and done SSE events with trace_id
    repo_dir = tmp_path / "repos" / "demo"
    repo_dir.mkdir(parents=True)
    monkeypatch.setattr(web_main, "_load_indexes", lambda name: (None, ASTIndex([])))

    def _fake_stream(*args, **kwargs):
        kwargs["trace"].update({"route": "semantic", "llm_ok": True, "status": "completed", "retrieved": []})
        yield {"type": "status", "message": "正在读取 app.py..."}
        yield {"type": "chunk", "content": "Hello "}
        yield {"type": "chunk", "content": "world"}

    monkeypatch.setattr(web_main, "stream_query_events", _fake_stream)
    sresp = client.post("/repos/demo/query/stream", json={"question": "hi"})
    assert sresp.status_code == 200
    assert "text/event-stream" in sresp.headers["content-type"]
    events = [
        json.loads(line[6:])
        for line in sresp.text.splitlines()
        if line.startswith("data: ")
    ]
    assert any(e["type"] == "status" for e in events)
    chunks = "".join(e["content"] for e in events if e["type"] == "chunk")
    done_ev = next(e for e in events if e["type"] == "done")
    assert chunks == "Hello world"
    assert done_ev["status"] == "completed"
    assert done_ev["trace_id"] is not None

    # Repo refresh endpoint reads origin and enqueues async refresh task
    monkeypatch.setattr(web_main, "read_origin", lambda p: "https://github.com/psf/requests.git")
    rresp = client.post("/repos/demo/refresh")
    assert rresp.status_code == 200
    assert rresp.json()["status"] == "queued"
    assert "task_id" in rresp.json()
