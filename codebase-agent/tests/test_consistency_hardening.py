"""Targeted regression tests for index snapshot consistency, parse retry recovery,
workspace isolation, PR symbol disambiguation & pinned checkout, stream finish_reason
& tool-call parity, citation-preserving cache, versioned file viewing, and benchmark accuracy."""

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import agent.react_loop as rl
import code_parser.repo_cache as rc
import retrieval.vector_store as vs_mod
import web.main as web_main
from analysis.impact import analyze_impact
from analysis.pr_diff import ChangedFile, PRDiff, PRInfo
from analysis.report import format_report
from code_parser.ast_parser import CodeNode, parse_repo
from code_parser.relationship import build_call_index, find_callers_for_node
from config.settings import Settings
from evaluation.ci_benchmark import evaluate
from retrieval.ast_index import ASTIndex
from web.main import app
from web.store import ConversationStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def _init_git_repo(repo: Path, files: dict[str, str], msg: str = "init") -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


class _InMemoryCollection:
    def __init__(self, name: str, fail_on_upsert_call: int | None = None):
        self.name = name
        self.docs: dict[str, dict] = {}
        self._upsert_calls = 0
        self._fail_on_upsert_call = fail_on_upsert_call

    def get(self, ids=None, include=None):
        if ids is None:
            keys = list(self.docs.keys())
        else:
            keys = [i for i in ids if i in self.docs]
        out = {"ids": keys}
        if include is None or "metadatas" in include:
            out["metadatas"] = [self.docs[k]["meta"] for k in keys]
        return out

    def upsert(self, ids, embeddings, metadatas):
        self._upsert_calls += 1
        if self._fail_on_upsert_call is not None and self._upsert_calls == self._fail_on_upsert_call:
            raise RuntimeError("Simulated Chroma second batch write failure")
        for i, cid in enumerate(ids):
            self.docs[cid] = {"emb": embeddings[i], "meta": metadatas[i]}

    def delete(self, ids):
        for cid in ids:
            self.docs.pop(cid, None)

    def count(self):
        return len(self.docs)

    def query(self, query_embeddings, n_results=5):
        items = list(self.docs.items())[:n_results]
        return {
            "ids": [[cid for cid, _ in items]],
            "metadatas": [[v["meta"] for _, v in items]],
            "distances": [[0.1 for _ in items]],
        }


class _InMemoryChromaClient:
    def __init__(self):
        self.collections: dict[str, _InMemoryCollection] = {}
        self.next_fail_on_upsert_call: int | None = None

    def get_or_create_collection(self, name: str, metadata=None):
        col = self.collections.get(name)
        if col is None:
            col = _InMemoryCollection(name, fail_on_upsert_call=self.next_fail_on_upsert_call)
            self.collections[name] = col
        return col

    def delete_collection(self, name: str):
        self.collections.pop(name, None)

    def list_collections(self):
        return list(self.collections.keys())


class _DummyEmbedder:
    model_name = "dummy-embed"

    def encode(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class _DictCache:
    def __init__(self):
        self.data: dict[str, str] = {}

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value: str, ttl: int = 86400):
        self.data[key] = value


def _isolate_web_env(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "workspace_tokens", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path / "repos"))
    monkeypatch.setattr(web_main.settings, "repo_cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(web_main.settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(web_main.settings, "allow_local_repos", True)
    monkeypatch.setattr(web_main, "_history", ConversationStore(str(tmp_path / "h.db")))
    monkeypatch.setattr(web_main, "_indexes", {})
    monkeypatch.setattr(web_main, "_cache", {})
    monkeypatch.setattr(web_main, "_snapshots", {})
    monkeypatch.setattr(web_main, "_handles", {})


# ---------------------------------------------------------------------------
# P1-1: Second-batch vector write failure must NOT pollute active index
# ---------------------------------------------------------------------------

def test_p1_1_second_batch_write_failure_preserves_clean_previous_snapshot(tmp_path: Path, monkeypatch):
    _isolate_web_env(tmp_path, monkeypatch)
    fake_client = _InMemoryChromaClient()
    monkeypatch.setattr(vs_mod, "_get_client", lambda _dir: fake_client)
    monkeypatch.setattr(web_main, "_embedder", _DummyEmbedder())

    repo = tmp_path / "live_proj"
    commit1 = _init_git_repo(repo, {"app.py": "def v1_only_func():\n    return 1\n"}, "v1")

    client = TestClient(app)
    r1 = client.post("/repos/analyze", json={"local_path": str(repo)})
    assert r1.status_code == 200

    st1 = client.get("/repos/live_proj/index-status").json()
    assert st1["published"] is True
    assert st1["stale"] is False
    snap1 = st1["active_snapshot_id"]
    col1 = st1["active_collection"]
    assert snap1
    assert col1 in fake_client.collections
    col1_ids_before = set(fake_client.collections[col1].docs.keys())
    assert len(col1_ids_before) == 1

    # Add 260 functions so VectorStore.add splits into 2 batches (256 + 4), then fail batch #2.
    many_funcs = "\n\n".join(f"def v2_func_{i}():\n    return {i}" for i in range(260))
    time.sleep(0.02)
    (repo / "app.py").write_text(many_funcs + "\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "v2 with 260 funcs")

    fake_client.next_fail_on_upsert_call = 2
    with pytest.raises(RuntimeError, match="second batch"):
        client.post("/repos/analyze", json={"local_path": str(repo), "refresh": True})

    # 1. Original collection is 100% untouched (still ONLY the 1 v1 node, no 256 leaked v2 records)
    assert set(fake_client.collections[col1].docs.keys()) == col1_ids_before
    # 2. Failed staging collection was dropped (no orphan collections left behind)
    assert list(fake_client.collections.keys()) == [col1]

    # 3. Search & index-status still serve snapshot v1 and surface the build failure clearly
    dbg = client.post("/repos/live_proj/search/debug", json={"query": "v1_only_func", "k": 5}).json()
    assert any(h["name"] == "v1_only_func" for h in dbg["fused"])
    assert not any(h["name"].startswith("v2_func_") for h in dbg["vector"])

    st2 = client.get("/repos/live_proj/index-status").json()
    assert st2["published"] is True
    assert st2["active_snapshot_id"] == snap1
    assert st2["active_commit_sha"] == commit1
    assert st2["stale"] is True
    assert st2["last_build_status"] == "failed"
    assert "second batch" in (st2["last_build_error"] or "")


def test_p1_1_managed_git_refresh_keeps_worktree_at_v1_on_failure_and_recovers(tmp_path: Path, monkeypatch):
    _isolate_web_env(tmp_path, monkeypatch)
    fake_client = _InMemoryChromaClient()
    monkeypatch.setattr(vs_mod, "_get_client", lambda _dir: fake_client)
    monkeypatch.setattr(web_main, "_embedder", _DummyEmbedder())

    origin = tmp_path / "origin_repo"
    c1 = _init_git_repo(origin, {"app.py": "def v1_entry():\n    return 1\n"}, "v1")
    managed = Path(web_main.settings.repos_dir) / "managed_proj"
    managed.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(managed)], check=True)
    # Bypass URL origin validation for local file:// test remote
    monkeypatch.setattr(web_main, "parse_repo_url", lambda url, allowed_hosts=None: "managed_proj")
    monkeypatch.setattr(web_main, "_reject_origin_mismatch", lambda d, u: None)

    client = TestClient(app)
    r1 = client.post("/repos/analyze", json={"repo_url": str(origin)})
    assert r1.status_code == 200
    assert _git(managed, "rev-parse", "HEAD") == c1

    # Push commit 2 with 260 functions to origin; fail 2nd vector batch during refresh
    many_funcs = "\n\n".join(f"def v2_entry_{i}():\n    return {i}" for i in range(260))
    (origin / "app.py").write_text(many_funcs + "\n", encoding="utf-8")
    _git(origin, "commit", "-q", "-am", "v2")
    c2 = _git(origin, "rev-parse", "HEAD")

    fake_client.next_fail_on_upsert_call = 2
    with pytest.raises(RuntimeError, match="second batch"):
        client.post("/repos/analyze", json={"repo_url": str(origin), "refresh": True})

    # Managed working tree must still be at c1 (never half-advanced)
    assert _git(managed, "rev-parse", "HEAD") == c1
    assert "v1_entry" in (managed / "app.py").read_text(encoding="utf-8")

    # Once vector store recovers, refresh advances to c2 cleanly and reports stale=False
    fake_client.next_fail_on_upsert_call = None
    r2 = client.post("/repos/analyze", json={"repo_url": str(origin), "refresh": True})
    assert r2.status_code == 200
    assert _git(managed, "rev-parse", "HEAD") == c2
    st = client.get("/repos/managed_proj/index-status").json()
    assert st["active_commit_sha"] == c2
    assert st["stale"] is False
    assert st["last_build_status"] == "succeeded"


# ---------------------------------------------------------------------------
# P1-2: Transient parse errors must retry on next run & distinguish empty repo
# ---------------------------------------------------------------------------

def test_p1_2_transient_parse_failure_retries_without_file_change(tmp_path: Path, monkeypatch):
    repo = tmp_path / "retry_repo"
    repo.mkdir()
    (repo / "ok.py").write_text("def recovered_fn():\n    return 99\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"

    # First parse fails transiently
    monkeypatch.setattr(rc, "parse_single_file", lambda fp, base: ([], "transient parser crash"))
    n1 = rc.parse_repo_cached(repo, cache_dir)
    assert n1 == []

    m1 = rc.read_index_metadata(repo, cache_dir)
    assert m1["has_parse_errors"] is True
    assert m1["parse_status"] == "partial_failure"
    assert m1["stale"] is True
    assert len(m1["failed_files"]) == 1

    # Restore real parser; file on disk has NOT changed (identical fingerprint!)
    from code_parser.ast_parser import parse_single_file as real_parse_single
    calls = {"count": 0}

    def _counting_parse(fp, base):
        calls["count"] += 1
        return real_parse_single(fp, base)

    monkeypatch.setattr(rc, "parse_single_file", _counting_parse)
    n2 = rc.parse_repo_cached(repo, cache_dir)
    assert calls["count"] == 1
    assert any(n.name == "recovered_fn" for n in n2)

    m2 = rc.read_index_metadata(repo, cache_dir)
    assert m2["has_parse_errors"] is False
    assert m2["parse_status"] == "ok"
    assert m2["stale"] is False

    # Empty repository has distinct is_empty_repo=True and has_parse_errors=False
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    n_empty = rc.parse_repo_cached(empty_repo, cache_dir)
    assert n_empty == []
    m_empty = rc.read_index_metadata(empty_repo, cache_dir)
    assert m_empty["is_empty_repo"] is True
    assert m_empty["has_parse_errors"] is False
    assert m_empty["parse_status"] == "empty_repo"


def test_p1_2_total_parse_outage_refuses_to_wipe_live_snapshot(tmp_path: Path, monkeypatch):
    _isolate_web_env(tmp_path, monkeypatch)
    fake_client = _InMemoryChromaClient()
    monkeypatch.setattr(vs_mod, "_get_client", lambda _dir: fake_client)
    monkeypatch.setattr(web_main, "_embedder", _DummyEmbedder())

    repo = tmp_path / "guard_proj"
    repo.mkdir()
    (repo / "svc.py").write_text("def healthy():\n    return 1\n", encoding="utf-8")

    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200
    snap1 = client.get("/repos/guard_proj/index-status").json()["active_snapshot_id"]

    # Simulate total parser outage on refresh
    time.sleep(0.02)
    (repo / "svc.py").write_text("def healthy_v2():\n    return 2\n", encoding="utf-8")
    monkeypatch.setattr(rc, "parse_single_file", lambda fp, base: ([], "grammar load error"))
    with pytest.raises(RuntimeError, match="所有源码文件均解析失败"):
        client.post("/repos/analyze", json={"local_path": str(repo), "refresh": True})

    st = client.get("/repos/guard_proj/index-status").json()
    assert st["active_snapshot_id"] == snap1
    assert st["last_build_status"] == "failed"


# ---------------------------------------------------------------------------
# P1-3: Full workspace isolation across read, recall, write, delete & tokens
# ---------------------------------------------------------------------------

def test_p1_3_workspace_isolation_enforced_across_query_write_recall_and_delete(tmp_path: Path, monkeypatch):
    _isolate_web_env(tmp_path, monkeypatch)
    fake_client = _InMemoryChromaClient()
    monkeypatch.setattr(vs_mod, "_get_client", lambda _dir: fake_client)
    monkeypatch.setattr(web_main, "_embedder", _DummyEmbedder())

    class _FakeChatIndex:
        def __init__(self):
            self.queried: list[str] = []
            self.deleted: list[str] = []
            self.added: list[str] = []

        def add(self, cid, mid, role, text, embedder):
            self.added.append(cid)

        def query(self, cid, q, embedder, k=4):
            self.queried.append(cid)
            return [{"role": "user", "text": "SECRET_A_VECTOR"}]

        def delete(self, cid):
            self.deleted.append(cid)

    chat_idx = _FakeChatIndex()
    monkeypatch.setattr(web_main, "_get_chat_index", lambda: chat_idx)

    repo = tmp_path / "shared_repo"
    repo.mkdir()
    (repo / "a.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200

    # Workspace A creates a conversation with secret message
    conv_a = client.post(
        "/conversations",
        json={"repo": "shared_repo", "title": "A Private"},
        headers={"X-Workspace-Id": "team-a"},
    ).json()["id"]
    web_main._history.add_message(conv_a, "user", "SECRET_A_HISTORY", workspace_id="team-a")

    # Data layer rejects cross-workspace message write
    with pytest.raises(PermissionError):
        web_main._history.add_message(conv_a, "user", "injected", workspace_id="team-b")

    # Workspace B cannot query using team-a's conversation_id or context_conversation_id
    r_q1 = client.post(
        "/repos/shared_repo/query",
        json={"question": "foo", "conversation_id": conv_a},
        headers={"X-Workspace-Id": "team-b"},
    )
    assert r_q1.status_code == 404
    r_q2 = client.post(
        "/repos/shared_repo/query",
        json={"question": "foo", "context_conversation_id": conv_a},
        headers={"X-Workspace-Id": "team-b"},
    )
    assert r_q2.status_code == 404
    r_qs = client.post(
        "/repos/shared_repo/query/stream",
        json={"question": "foo", "conversation_id": conv_a},
        headers={"X-Workspace-Id": "team-b"},
    )
    assert r_qs.status_code == 404
    assert conv_a not in chat_idx.queried

    # Workspace B cannot delete team-a's conversation or its vector index
    r_del = client.delete(f"/conversations/{conv_a}", headers={"X-Workspace-Id": "team-b"})
    assert r_del.status_code == 404
    assert conv_a not in chat_idx.deleted
    assert web_main._history.get(conv_a, workspace_id="team-a") is not None

    # Workspace B deleting repo must NOT delete team-a's conversations or vectors
    r_repo_del = client.delete("/repos/shared_repo", headers={"X-Workspace-Id": "team-b"})
    assert r_repo_del.status_code == 200
    assert r_repo_del.json()["status"] == "deleted_workspace_data"
    assert web_main._history.get(conv_a, workspace_id="team-a") is not None
    assert conv_a not in chat_idx.deleted

    # Multi-tenant token binds verified workspace and blocks spoofed X-Workspace-Id
    monkeypatch.setattr(web_main.settings, "workspace_tokens", "tok-a=team-a,tok-b=team-b")
    r_ok = client.get("/conversations", headers={"Authorization": "Bearer tok-a"})
    assert r_ok.status_code == 200
    assert len(r_ok.json()) == 1
    r_spoof = client.get(
        "/conversations",
        headers={"Authorization": "Bearer tok-a", "X-Workspace-Id": "team-b"},
    )
    assert r_spoof.status_code == 403


# ---------------------------------------------------------------------------
# P1-4 & P2-3: PR same-name symbol counting, reverse call index & warnings
# ---------------------------------------------------------------------------

def test_p1_4_nine_files_modifying_same_name_run_scores_high(tmp_path: Path):
    files = []
    for i in range(1, 10):
        rel = f"mod_{i}.py"
        (tmp_path / rel).write_text(f"def run():\n    return {i}\n", encoding="utf-8")
        files.append(ChangedFile(
            path=rel, additions=1, deletions=1,
            patch=f"@@ -1,2 +1,2 @@\n def run():\n-    return 0\n+    return {i}\n",
            status="modified",
        ))
    pr = PRInfo(owner="o", repo="r", number=9, title="Nine runs", description="",
                base_branch="main", head_branch="feat", base_sha="aaaaaaa", head_sha="bbbbbbb")
    impact = analyze_impact(PRDiff(pr=pr, files=files), str(tmp_path))
    assert len(impact["changed_functions"]) == 9
    assert impact["risk_score"] == "high"
    assert len(impact["impacted_callers"]) == 9


def test_p2_3_reverse_call_index_matches_naive_lookup_including_deleted_symbol():
    nodes = [
        CodeNode("a.py:target_fn:1", "function", "target_fn", "a.py", 1, 3, "def target_fn():", ""),
        CodeNode("b.py:caller_1:1", "function", "caller_1", "b.py", 1, 3, "def caller_1():", "",
                 calls=["target_fn", "gone_fn"], imports=["import a", "import oldmod"]),
    ]
    for i in range(500):
        nodes.append(CodeNode(
            f"m{i}.py:fn_{i}:1", "function", f"fn_{i}", f"m{i}.py", 1, 2, f"def fn_{i}():", "",
            calls=["target_fn"] if i % 50 == 0 else [f"fn_{(i + 1) % 500}"],
        ))
    deleted = CodeNode("oldmod.py:gone_fn:1", "function", "gone_fn", "oldmod.py", 1, 3, "def gone_fn():", "")

    idx = build_call_index(nodes)
    assert {c.node_id for c in idx.find_callers(nodes[0])} == {c.node_id for c in find_callers_for_node(nodes, nodes[0])}
    assert {c.node_id for c in idx.find_callers(deleted)} == {c.node_id for c in find_callers_for_node(nodes, deleted)}


def test_p1_4_report_surfaces_incomplete_comparison_warnings(tmp_path: Path):
    (tmp_path / "x.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    pr = PRInfo(owner="o", repo="r", number=10, title="Warn PR", description="",
                base_branch="main", head_branch="feat", base_sha="1111111", head_sha="2222222")
    diff = PRDiff(pr=pr, files=[ChangedFile(
        path="x.py", additions=1, deletions=0, patch="@@ -1,2 +1,2 @@\n def f():\n+    return 1\n", status="modified"
    )])
    warn_msg = "未能检出 PR base 提交（1111111），已跳过删除函数静态对比"
    impact = analyze_impact(diff, str(tmp_path), analysis_warnings=[warn_msg])
    rep = format_report(diff, impact, "summary")
    assert warn_msg in rep["analysis_warnings"]
    assert warn_msg in rep["markdown_report"]


# ---------------------------------------------------------------------------
# P2-1: finish_reason="length" marked partial & all >4 tool calls answered
# ---------------------------------------------------------------------------

def test_p2_1_stream_length_truncation_not_saved_and_all_tool_calls_answered(tmp_path: Path, monkeypatch):
    repo = tmp_path / "stream_repo"
    repo.mkdir()
    (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    nodes = parse_repo(str(repo))
    ast_idx = ASTIndex(nodes)
    fake_cache = _DictCache()
    monkeypatch.setattr(rl, "_open_cache", lambda _s: fake_cache)
    cfg = Settings(llm_api_key="k", llm_base_url="http://localhost:9999/v1")

    # Case A: finish_reason="length" -> status="partial", llm_ok=False, NOT cached
    def _len_stream(**kwargs):
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="half answer", tool_calls=None), finish_reason=None)]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="length")]),
        ])

    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_len_stream))
    ))
    trace_len: dict = {}
    list(rl.stream_query_events("explain alpha", str(repo), None, ast_idx, _DummyEmbedder(), cfg, trace=trace_len))
    assert trace_len["status"] == "partial"
    assert trace_len["llm_ok"] is False
    assert trace_len["finish_reason"] == "length"
    assert fake_cache.data == {}

    # Case B: Model emits 6 tool calls in round 1 -> ALL 6 tool_call_ids must have matching tool messages
    captured_rounds: list[list[dict]] = []

    def _six_tools_stream(**kwargs):
        captured_rounds.append([dict(m) for m in kwargs["messages"]])
        if len(captured_rounds) == 1:
            tcs = [
                SimpleNamespace(
                    index=i,
                    id=f"call_{i}",
                    function=SimpleNamespace(name="find_callers", arguments='{"symbol": "alpha"}'),
                )
                for i in range(6)
            ]
            return iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=tcs), finish_reason=None)]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="tool_calls")]),
            ])
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Final answer", tool_calls=None), finish_reason="stop")]),
        ])

    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_six_tools_stream))
    ))
    trace_tc: dict = {}
    list(rl.stream_query_events("trace alpha callers", str(repo), None, ast_idx, _DummyEmbedder(), cfg, trace=trace_tc))
    assert trace_tc["status"] == "completed"
    assert len(captured_rounds) == 2
    tool_msgs = [m for m in captured_rounds[1] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == [f"call_{i}" for i in range(6)]
    assert "skipped" in tool_msgs[4]["content"].lower()
    assert "skipped" in tool_msgs[5]["content"].lower()


# ---------------------------------------------------------------------------
# P2-2: Cache preserves citations & scope separation; versioned file viewer
# ---------------------------------------------------------------------------

def test_p2_2_cache_hit_preserves_citations_and_scope_changes_key(tmp_path: Path, monkeypatch):
    repo = tmp_path / "cite_cache_repo"
    commit1 = _init_git_repo(repo, {"auth.py": "def check_auth():\n    return True\n"}, "v1")
    nodes = parse_repo(str(repo))
    ast_idx = ASTIndex(nodes)
    fake_cache = _DictCache()
    monkeypatch.setattr(rl, "_open_cache", lambda _s: fake_cache)
    cfg = Settings(llm_api_key="k", llm_base_url="http://localhost:9999/v1", repo_cache_dir=str(tmp_path / "cache"))

    # Cache key changes when scope or index_version changes on the SAME git commit
    k_a = rl._cache_key("r", str(repo), "q", cfg, None, None, scope={"subdir": "pkg_a"})
    k_b = rl._cache_key("r", str(repo), "q", cfg, None, None, scope={"subdir": "pkg_b"})
    k_v2 = rl._cache_key("r", str(repo), "q", cfg, None, None, index_version="snap_v2", scope={"subdir": "pkg_a"})
    assert k_a != k_b
    assert k_a != k_v2

    calls = {"llm": 0}

    def _fake_react(*args, **kwargs):
        calls["llm"] += 1
        return "check_auth returns True.", 10, 5, 0

    monkeypatch.setattr(rl, "_run_react_chat", _fake_react)
    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace())

    t1: dict = {}
    ans1 = rl.process_query(
        "how does check_auth work?", str(repo), None, ast_idx, _DummyEmbedder(), cfg,
        trace=t1, commit_sha=commit1, snapshot_id="snap_1",
    )
    assert calls["llm"] == 1
    assert t1["citations"] and t1["commit_sha"] == commit1

    # Second call hits cache -> zero LLM calls AND citations + commit_sha + snapshot_id preserved!
    t2: dict = {}
    ans2 = rl.process_query(
        "how does check_auth work?", str(repo), None, ast_idx, _DummyEmbedder(), cfg,
        trace=t2, commit_sha=commit1, snapshot_id="snap_1",
    )
    assert calls["llm"] == 1
    assert ans2 == ans1
    assert t2["cached"] is True
    assert t2["citations"] == t1["citations"]
    assert t2["commit_sha"] == commit1
    assert t2["snapshot_id"] == "snap_1"

    # Streaming path also preserves citations and commit_sha on cache hit
    ts: dict = {}
    stream_chunks = [
        ev["content"] for ev in rl.stream_query_events(
            "how does check_auth work?", str(repo), None, ast_idx, _DummyEmbedder(), cfg,
            trace=ts, commit_sha=commit1, snapshot_id="snap_1",
        )
        if ev.get("type") == "chunk"
    ]
    assert "".join(stream_chunks) == ans1
    assert ts["cached"] is True
    assert ts["citations"] == t1["citations"]
    assert ts["commit_sha"] == commit1


def test_p2_2_file_endpoint_reads_exact_git_commit_ref(tmp_path: Path, monkeypatch):
    _isolate_web_env(tmp_path, monkeypatch)
    fake_client = _InMemoryChromaClient()
    monkeypatch.setattr(vs_mod, "_get_client", lambda _dir: fake_client)
    monkeypatch.setattr(web_main, "_embedder", _DummyEmbedder())

    repo = tmp_path / "ver_repo"
    commit1 = _init_git_repo(repo, {"mod.py": "def ver():\n    return 'v1'\n"}, "v1")
    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200

    (repo / "mod.py").write_text("def ver():\n    return 'v2'\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "v2")
    commit2 = _git(repo, "rev-parse", "HEAD")
    assert commit2 != commit1

    # Requesting commit1 returns v1 source even though working tree is at v2
    web_main._read_git_blob_cached.cache_clear()
    orig_run = web_main.subprocess.run
    git_show_calls = {"n": 0}

    def _counting_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "show" in cmd:
            git_show_calls["n"] += 1
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(web_main.subprocess, "run", _counting_run)
    r_old = client.get(f"/repos/ver_repo/file?path=mod.py&ref={commit1}&start=1")
    assert r_old.status_code == 200
    body = r_old.json()
    assert "'v1'" in body["content"]
    assert body["ref"] == commit1
    assert body["ref_fallback"] is False
    # Paging the same immutable commit blob hits the LRU cache without respawning git show
    r_page2 = client.get(f"/repos/ver_repo/file?path=mod.py&ref={commit1}&start=2")
    assert r_page2.status_code == 200
    assert git_show_calls["n"] == 1


# ---------------------------------------------------------------------------
# P2-4: Benchmark must NOT rate 0 citations as 100% & must verify real snapshots
# ---------------------------------------------------------------------------

def test_p2_4_benchmark_zero_citations_is_zero_and_real_snapshot_verified(tmp_path: Path):
    cases = [{"question": "where is alpha defined?", "source_file": "a.py"}]

    # Empty index -> 0 citations -> 0.0 accuracy & 0.0 coverage (never 1.0!)
    empty_res = evaluate([], cases, k=3)
    assert empty_res["total_citations"] == 0
    assert empty_res["citation_validity_rate"] == 0.0
    assert empty_res["citation_accuracy_rate"] == 0.0
    assert empty_res["citation_coverage_rate"] == 0.0

    # Real git snapshot verification
    repo = tmp_path / "bench_repo"
    sha = _init_git_repo(repo, {"a.py": "def alpha():\n    return 1\n"}, "init")
    real_nodes = [
        {
            "node_id": "a.py:alpha:1", "type": "function", "name": "alpha",
            "file_path": "a.py", "start_line": 1, "end_line": 2,
            "signature": "def alpha():", "docstring": "", "calls": [],
            "body": "def alpha():\n    return 1", "parent_class": "", "imports": [],
        }
    ]
    ok_res = evaluate(real_nodes, cases, k=3, repo_root=repo, git_ref=sha)
    assert ok_res["citation_accuracy_rate"] == 1.0
    assert ok_res["citation_coverage_rate"] == 1.0

    # Out-of-bounds line range must fail snapshot verification
    bad_nodes = [dict(real_nodes[0], end_line=99)]
    bad_res = evaluate(bad_nodes, cases, k=3, repo_root=repo, git_ref=sha)
    assert bad_res["citation_accuracy_rate"] == 0.0
    assert bad_res["citation_coverage_rate"] == 0.0
