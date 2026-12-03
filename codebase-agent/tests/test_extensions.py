"""Regression tests for feature extensions (incremental cache, scope, local repo,
index status, search debug, citations, cooperative cancel, atomic swap, workspace
isolation, PR 3-section report, multi-language config, and UI hooks)."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent.react_loop import process_query, stream_query_events
from analysis.impact import analyze_impact
from analysis.pr_diff import ChangedFile, PRDiff, PRInfo
from analysis.report import format_report
from code_parser.ast_parser import (
    _LANG_CONFIG,
    _detect_language,
    CodeNode,
    parse_repo,
)
from code_parser.repo_cache import (
    parse_repo_cached,
    read_index_metadata,
    save_repo_scope,
)
from config.settings import Settings
from evaluation.ci_benchmark import evaluate, load_dataset
from retrieval.ast_index import ASTIndex
import web.main as web_main
from web.main import app
from web.store import ConversationStore


def _make_fake_vs(nodes: list[CodeNode]):
    class _FakeVS:
        def search(self, query, embedder, k=5):
            return [
                SimpleNamespace(
                    node_id=n.node_id,
                    name=n.name,
                    file_path=n.file_path,
                    start_line=n.start_line,
                    end_line=n.end_line,
                    score=0.25,
                )
                for n in nodes[:k]
            ]

    return _FakeVS()


def test_incremental_file_cache_and_index_metadata(tmp_path: Path):
    repo = tmp_path / "inc_repo"
    repo.mkdir()
    (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"

    n1 = parse_repo_cached(repo, cache_dir)
    assert any(n.name == "alpha" for n in n1)
    m1 = read_index_metadata(repo, cache_dir)
    assert m1["cached"] is True
    assert m1["stale"] is False
    assert m1["files_total"] == 2
    assert m1["reparsed_files"] == 2
    assert m1["reused_files"] == 0

    time.sleep(0.02)
    (repo / "b.py").write_text("def beta_v2():\n    return 22\n", encoding="utf-8")
    m_stale = read_index_metadata(repo, cache_dir)
    assert m_stale["stale"] is True

    n2 = parse_repo_cached(repo, cache_dir)
    assert any(n.name == "beta_v2" for n in n2)
    assert any(n.name == "alpha" for n in n2)
    m2 = read_index_metadata(repo, cache_dir)
    assert m2["stale"] is False
    assert m2["reused_files"] == 1
    assert m2["reparsed_files"] == 1


def test_monorepo_scope_filtering_and_traversal_rejection(tmp_path: Path):
    repo = tmp_path / "mono"
    (repo / "packages" / "api").mkdir(parents=True)
    (repo / "packages" / "web").mkdir(parents=True)
    (repo / "packages" / "api" / "service.py").write_text("def serve():\n    return 'ok'\n", encoding="utf-8")
    (repo / "packages" / "api" / "test_service.py").write_text("def test_serve():\n    pass\n", encoding="utf-8")
    (repo / "packages" / "web" / "app.js").write_text("function render() { return 1; }\n", encoding="utf-8")

    scoped = parse_repo(
        str(repo),
        subdir="packages/api",
        exclude_patterns=["*test_*.py"],
        languages=["python"],
    )
    names = {n.name for n in scoped}
    assert "serve" in names
    assert "test_serve" not in names
    assert "render" not in names

    with pytest.raises(ValueError):
        parse_repo(str(repo), subdir="../outside")

    cache_dir = tmp_path / "cache"
    save_repo_scope(repo, cache_dir, subdir="packages/api", exclude_patterns=["*test_*.py"], languages=["python"])
    cached = parse_repo_cached(repo, cache_dir)
    assert any(n.name == "serve" for n in cached)
    assert not any(n.name == "render" for n in cached)


def test_multilanguage_extensions_registered():
    for lang in ("python", "go", "javascript", "typescript", "java", "rust", "c", "cpp"):
        assert lang in _LANG_CONFIG
    assert _detect_language("Main.java") == "java"
    assert _detect_language("lib.rs") == "rust"
    assert _detect_language("util.c") == "c"
    assert _detect_language("engine.cpp") == "cpp"
    assert _detect_language("engine.hpp") == "cpp"


def test_local_repo_permission_and_safe_delete(tmp_path: Path, monkeypatch):
    local_dir = tmp_path / "my_local_proj"
    local_dir.mkdir()
    (local_dir / "core.py").write_text("def compute():\n    return 42\n", encoding="utf-8")

    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path / "repos"))
    monkeypatch.setattr(web_main.settings, "repo_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(web_main.settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(web_main, "_history", ConversationStore(tmp_path / "h.db"))
    monkeypatch.setattr(web_main, "_indexes", {})
    monkeypatch.setattr(web_main, "_cache", {})
    monkeypatch.setattr(web_main, "_embedder", SimpleNamespace())

    def _fake_load(repo_name):
        nodes = web_main._parse_nodes(repo_name)
        return nodes, _make_fake_vs(nodes), ASTIndex(nodes)

    monkeypatch.setattr(web_main, "_load_nodes_and_index", _fake_load)

    client = TestClient(app)

    # Disabled by default -> 403
    monkeypatch.setattr(web_main.settings, "allow_local_repos", False)
    r_denied = client.post("/repos/analyze", json={"local_path": str(local_dir)})
    assert r_denied.status_code == 403

    # Enabled -> analyzes local directory without cloning
    monkeypatch.setattr(web_main.settings, "allow_local_repos", True)
    r_ok = client.post("/repos/analyze", json={"local_path": str(local_dir)})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["repo_name"] == "my_local_proj"
    assert body["nodes_count"] >= 1

    # Index status reports local repo and freshness
    st = client.get("/repos/my_local_proj/index-status")
    assert st.status_code == 200
    st_json = st.json()
    assert st_json["is_local"] is True
    assert st_json["stale"] is False
    assert st_json["nodes_count"] >= 1

    # Search debug returns all 4 channels
    dbg = client.post("/repos/my_local_proj/search/debug", json={"query": "compute", "k": 5})
    assert dbg.status_code == 200
    dbg_json = dbg.json()
    for key in ("route", "overview", "ast", "vector", "bm25", "fused"):
        assert key in dbg_json
    assert any(h["name"] == "compute" for h in dbg_json["ast"])
    assert any("similarity" in h for h in dbg_json["vector"])

    # Deleting a local repo unregisters it without deleting the user's source directory
    r_del = client.delete("/repos/my_local_proj")
    assert r_del.status_code == 200
    assert local_dir.exists()
    assert (local_dir / "core.py").exists()


def test_atomic_index_swap_preserves_previous_snapshot_on_failure(tmp_path: Path, monkeypatch):
    local_dir = tmp_path / "atomic_repo"
    local_dir.mkdir()
    (local_dir / "app.py").write_text("def old_fn():\n    return 1\n", encoding="utf-8")

    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path / "repos"))
    monkeypatch.setattr(web_main.settings, "repo_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(web_main.settings, "allow_local_repos", True)
    monkeypatch.setattr(web_main, "_history", ConversationStore(tmp_path / "h.db"))
    monkeypatch.setattr(web_main, "_indexes", {})
    monkeypatch.setattr(web_main, "_cache", {})

    old_nodes = parse_repo(str(local_dir))
    old_pair = (_make_fake_vs(old_nodes), ASTIndex(old_nodes))

    def _ok_load(_name):
        return old_nodes, old_pair[0], old_pair[1]

    monkeypatch.setattr(web_main, "_load_nodes_and_index", _ok_load)
    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(local_dir)}).status_code == 200
    assert web_main._indexes["atomic_repo"] == old_pair

    def _boom_load(_name):
        raise RuntimeError("embedding boom")

    monkeypatch.setattr(web_main, "_load_nodes_and_index", _boom_load)
    with pytest.raises(RuntimeError):
        client.post("/repos/analyze", json={"local_path": str(local_dir), "refresh": True})

    # Previous live index must still be intact
    assert web_main._indexes["atomic_repo"] == old_pair
    assert "atomic_repo" in web_main._cache


def test_query_returns_citations_and_stream_cancel_closes_upstream(tmp_path: Path, monkeypatch):
    repo = tmp_path / "cite_repo"
    repo.mkdir()
    (repo / "auth.py").write_text("def verify_token(tok):\n    return tok == 'ok'\n", encoding="utf-8")
    nodes = parse_repo(str(repo))
    ast_idx = ASTIndex(nodes)
    vs = _make_fake_vs(nodes)
    cfg = Settings(llm_api_key="test-key", llm_base_url="http://localhost:9999/v1")

    # 1. Sync query produces structured citations
    def _fake_react(_client, _model, _messages, _repo_path, _vs, _ast, _emb, **_kw):
        return "verify_token validates the token.", 10, 5, 1

    monkeypatch.setattr("agent.react_loop._run_react_chat", _fake_react)
    monkeypatch.setattr("agent.react_loop.OpenAI", lambda **kw: SimpleNamespace())

    trace: dict = {}
    ans = process_query(
        "how does verify_token work?",
        str(repo),
        vs,
        ast_idx,
        SimpleNamespace(),
        cfg,
        trace=trace,
    )
    assert "verify_token" in ans
    assert trace.get("citations")
    c0 = trace["citations"][0]
    assert c0["file_path"] == "auth.py"
    assert c0["start_line"] == 1
    assert "verify_token" in c0["snippet"]

    # 2. Cooperative cancellation closes upstream stream cleanly
    closed = {"flag": False}
    cancel_ev = threading.Event()

    class _FakeStream:
        def __init__(self):
            self._n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self._n += 1
            if self._n == 1:
                return SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="part1", tool_calls=None))]
                )
            cancel_ev.set()
            return SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="part2", tool_calls=None))]
            )

        def close(self):
            closed["flag"] = True

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: _FakeStream()))
    )
    monkeypatch.setattr("agent.react_loop.OpenAI", lambda **kw: fake_client)

    s_trace: dict = {}
    events = list(
        stream_query_events(
            "explain verify_token",
            str(repo),
            vs,
            ast_idx,
            SimpleNamespace(),
            cfg,
            trace=s_trace,
            cancel_event=cancel_ev,
        )
    )
    assert closed["flag"] is True
    assert s_trace.get("status") == "cancelled"
    assert any(ev.get("type") == "chunk" and ev.get("content") == "part1" for ev in events)


def test_workspace_isolation_for_conversations_traces_and_tasks(tmp_path: Path, monkeypatch):
    store = ConversationStore(tmp_path / "ws.db")
    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main, "_history", store)

    client = TestClient(app)
    r_a = client.post(
        "/conversations",
        json={"repo": "demo", "title": "A secret"},
        headers={"X-Workspace-Id": "team-a"},
    )
    r_b = client.post(
        "/conversations",
        json={"repo": "demo", "title": "B secret"},
        headers={"X-Workspace-Id": "team-b"},
    )
    assert r_a.status_code == 200 and r_b.status_code == 200
    cid_a = r_a.json()["id"]

    list_a = client.get("/conversations", headers={"X-Workspace-Id": "team-a"}).json()
    list_b = client.get("/conversations", headers={"X-Workspace-Id": "team-b"}).json()
    assert [c["title"] for c in list_a] == ["A secret"]
    assert [c["title"] for c in list_b] == ["B secret"]

    # Cross-workspace read returns 404
    assert client.get(f"/conversations/{cid_a}", headers={"X-Workspace-Id": "team-b"}).status_code == 404

    # Traces and tasks are also scoped per workspace
    store.add_trace({"repo": "demo", "question": "q-a", "route": "default", "llm_ok": True}, workspace_id="team-a")
    store.add_trace({"repo": "demo", "question": "q-b", "route": "default", "llm_ok": True}, workspace_id="team-b")
    ta = client.get("/traces", headers={"X-Workspace-Id": "team-a"}).json()
    assert [t["question"] for t in ta] == ["q-a"]

    store.create_task("task-a", "demo", time.time(), workspace_id="team-a")
    assert client.get("/tasks/task-a", headers={"X-Workspace-Id": "team-a"}).status_code == 200
    assert client.get("/tasks/task-a", headers={"X-Workspace-Id": "team-b"}).status_code == 404


def test_pr_report_has_three_clear_sections(tmp_path: Path):
    (tmp_path / "svc.py").write_text("def handle():\n    return 1\n", encoding="utf-8")
    pr = PRInfo(owner="o", repo="r", number=7, title="Update svc", description="",
                base_branch="main", head_branch="feat",
                base_sha="1111111", head_sha="2222222")
    diff = PRDiff(
        pr=pr,
        files=[ChangedFile(path="svc.py", additions=1, deletions=0,
                           patch="@@ -1,2 +1,2 @@\n def handle():\n-    return 0\n+    return 1\n",
                           status="modified")],
    )
    impact = analyze_impact(diff, str(tmp_path))
    md = format_report(diff, impact, "Looks good.")["markdown_report"]
    assert "## 一、静态事实" in md
    assert "## 二、推断影响与风险评估" in md
    assert "## 三、AI 总结与评审建议" in md


def test_ci_benchmark_reports_citation_validity():
    data_path = Path(__file__).resolve().parents[1] / "evaluation" / "data" / "ci_smoke.json"
    dataset = load_dataset(data_path)
    report = evaluate(dataset["nodes"], dataset["cases"], k=3)
    assert "citation_validity_rate" in report
    assert report["citation_validity_rate"] >= 0.9


def test_frontend_includes_extension_modals_and_citations():
    static = Path(__file__).resolve().parents[1] / "web" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    assert 'id="indexStatusModal"' in html
    assert 'id="searchDebugModal"' in html
    assert 'id="repoSubdir"' in html
    assert 'id="modelSelect"' in html
    assert "addCitations" in js
    assert "/index-status" in js
    assert "/search/debug" in js
