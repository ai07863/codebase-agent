"""Regression tests for every P1/P2 audit finding and phase-2 reliability fixes."""

import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent.react_loop import _cache_key, _repo_revision, stream_query_events
from analysis.impact import analyze_impact
from analysis.pr_checkout import CommitWorktree
from analysis.pr_diff import ChangedFile, PRDiff, PRInfo
from analysis.report import format_report
from code_parser.ast_parser import CodeNode, parse_repo
from code_parser.relationship import build_call_graph, graph_data
from code_parser.repo_cache import parse_repo_cached, source_fingerprint
from config.settings import Settings
from retrieval.ast_index import ASTIndex
from retrieval.vector_store import VectorStore
import web.main as web_main
from web.main import app
from web.store import ConversationStore


def test_p1_1_readme_change_invalidates_repo_cache_and_version_check(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# Old Docs\nUse port 8000\n", encoding="utf-8")
    cache_dir = tmp_path / "cache"

    n1 = parse_repo_cached(repo, cache_dir)
    doc1 = next(n for n in n1 if n.type == "doc")
    assert "Old Docs" in doc1.body

    time.sleep(0.02)
    (repo / "README.md").write_text("# New Docs\nUse port 9000 with TLS\n", encoding="utf-8")
    n2 = parse_repo_cached(repo, cache_dir)
    doc2 = next(n for n in n2 if n.type == "doc")
    assert "New Docs" in doc2.body

    # Legacy cache file without version field must be ignored
    cache_files = list(cache_dir.glob("nodes-*.json"))
    assert len(cache_files) == 1
    raw = json.loads(cache_files[0].read_text(encoding="utf-8"))
    raw.pop("version", None)
    raw["nodes"] = []
    cache_files[0].write_text(json.dumps(raw), encoding="utf-8")
    n3 = parse_repo_cached(repo, cache_dir)
    assert len(n3) >= 2


def test_p1_2_commit_worktree_checks_out_exact_base_sha(tmp_path: Path):
    origin = tmp_path / "origin"
    origin.mkdir()

    def _git(cwd, *args):
        return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True).stdout.strip()

    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "config", "user.email", "t@example.com")
    _git(origin, "config", "user.name", "T")
    (origin / "a.py").write_text("def main_only():\n    return 1\n", encoding="utf-8")
    _git(origin, "add", "a.py")
    _git(origin, "commit", "-q", "-m", "main commit")

    _git(origin, "checkout", "-q", "-b", "release")
    (origin / "a.py").write_text("def rel_func():\n    return 2\n", encoding="utf-8")
    _git(origin, "commit", "-q", "-am", "release base")
    base_sha = _git(origin, "rev-parse", "HEAD")

    _git(origin, "checkout", "-q", "main")
    shared = tmp_path / "shared"
    subprocess.run(["git", "clone", "-q", str(origin), str(shared)], check=True)

    with CommitWorktree(shared, base_sha, label="base") as base_tree:
        content = (base_tree / "a.py").read_text(encoding="utf-8")
        assert "rel_func" in content
        assert "main_only" not in content
    assert _git(shared, "rev-parse", "--abbrev-ref", "HEAD") == "main"


def test_p1_3_call_graph_and_graph_data_keep_same_name_functions_distinct():
    nodes = [
        CodeNode("a.py:run:1", "function", "run", "a.py", 1, 3, "def run():", "", calls=["left"]),
        CodeNode("a.py:left:5", "function", "left", "a.py", 5, 7, "def left():", ""),
        CodeNode("b.py:run:1", "function", "run", "b.py", 1, 3, "def run():", "", calls=["right"]),
        CodeNode("b.py:right:5", "function", "right", "b.py", 5, 7, "def right():", ""),
    ]
    g = build_call_graph(nodes)
    assert g["a.py:run:1"] == ["a.py:left:5"]
    assert g["b.py:run:1"] == ["b.py:right:5"]

    gd = graph_data(nodes)
    by_id = {n["id"]: n for n in gd["nodes"]}
    assert "a.py:run:1" in by_id and "b.py:run:1" in by_id
    assert by_id["a.py:run:1"]["file"] == "a.py"
    assert by_id["b.py:run:1"]["file"] == "b.py"
    assert {"source": "a.py:run:1", "target": "b.py:right:5"} not in gd["edges"]
    assert {"source": "b.py:run:1", "target": "a.py:left:5"} not in gd["edges"]


def test_p1_4_stream_query_events_executes_react_tool_calls(monkeypatch, tmp_path: Path):
    (tmp_path / "srv.py").write_text("def handle():\n    return helper()\n\ndef helper():\n    return 42\n", encoding="utf-8")
    nodes = parse_repo(str(tmp_path))
    idx = ASTIndex(nodes)

    class _EmptyVS:
        def search(self, query, embedder, k=5):
            return []

    round_no = {"n": 0}

    def _chunk(content=None, tool_calls=None):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls))])

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            pass

        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    round_no["n"] += 1
                    assert kwargs.get("stream") is True
                    if round_no["n"] == 1:
                        assert kwargs.get("tools")
                        # Split tool arguments across two streamed deltas
                        tc1 = SimpleNamespace(index=0, id="call_1", function=SimpleNamespace(name="find_callers", arguments='{"sym'))
                        tc2 = SimpleNamespace(index=0, id=None, function=SimpleNamespace(name="", arguments='bol": "helper"}'))
                        return iter([_chunk(tool_calls=[tc1]), _chunk(tool_calls=[tc2])])
                    return iter([_chunk(content="handle "), _chunk(content="calls helper.")])

    import agent.react_loop as rl
    monkeypatch.setattr(rl, "OpenAI", _FakeOpenAI)
    monkeypatch.setattr(rl, "_open_cache", lambda settings: None)

    trace = {}
    events = list(stream_query_events("who calls helper?", str(tmp_path), _EmptyVS(), idx, None, Settings(), trace=trace))
    statuses = [e["message"] for e in events if e["type"] == "status"]
    answer = "".join(e["content"] for e in events if e["type"] == "chunk")
    assert round_no["n"] == 2
    assert any("helper" in s for s in statuses)
    assert answer == "handle calls helper."
    assert trace["status"] == "completed"
    assert trace["tool_calls"] == 1


def test_p1_5_partial_stream_is_marked_and_not_persisted_to_history(monkeypatch, tmp_path: Path):
    client = TestClient(app)
    store = ConversationStore(str(tmp_path / "history.db"))
    conv_id = store.create("demo", "partial test")
    repo_dir = tmp_path / "repos" / "demo"
    repo_dir.mkdir(parents=True)

    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path / "repos"))
    monkeypatch.setattr(web_main, "_history", store)
    monkeypatch.setattr(web_main, "_embedder", None)
    monkeypatch.setattr(web_main, "_load_indexes", lambda name: (None, ASTIndex([])))

    def _interrupted_stream(*args, **kwargs):
        trace = kwargs["trace"]
        yield {"type": "chunk", "content": "part one"}
        trace.update({"status": "partial", "llm_ok": False, "llm_error": "ConnectionResetError", "fallback": True})

    monkeypatch.setattr(web_main, "stream_query_events", _interrupted_stream)
    resp = client.post("/repos/demo/query/stream", json={"question": "explain", "conversation_id": conv_id})
    assert resp.status_code == 200
    events = [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]
    done_ev = next(e for e in events if e["type"] == "done")
    assert done_ev["status"] == "partial"
    assert done_ev["error"] == "ConnectionResetError"
    # Partial answer MUST NOT pollute conversation history
    assert store.message_count(conv_id) == 0


def test_p2_6_empty_nodes_snapshot_clears_stale_vectors():
    class _FakeCollection:
        def __init__(self):
            self.stored = {"old.py:fn:1#0": {"hash": "abc"}}

        def get(self, ids=None, include=None):
            if ids is None:
                return {"ids": list(self.stored.keys()), "metadatas": list(self.stored.values())}
            return {"ids": [], "metadatas": []}

        def upsert(self, **kwargs):
            raise AssertionError("should not upsert on empty nodes")

        def delete(self, ids):
            for i in ids:
                self.stored.pop(i, None)

    vs = VectorStore.__new__(VectorStore)
    vs.collection = _FakeCollection()
    vs.add([], SimpleNamespace(model_name="m"))
    assert vs.collection.stored == {}


def test_p2_7_pr_risk_handles_sensitive_config_unassessed_and_diff_truncation(tmp_path: Path):
    (tmp_path / "app.yaml").write_text("replicas: 0\n", encoding="utf-8")
    diff_cfg = PRDiff(
        pr=PRInfo("o", "r", 10, "Scale down", "", "main", "scale", base_sha="a" * 40, head_sha="b" * 40),
        files=[ChangedFile("app.yaml", 1, 1, "@@ -1,1 +1,1 @@\n-replicas: 2\n+replicas: 0\n", "modified")],
    )
    impact_cfg = analyze_impact(diff_cfg, str(tmp_path))
    assert impact_cfg["risk_score"] == "high"
    assert "app.yaml" in impact_cfg["sensitive_files"]
    rep = format_report(diff_cfg, impact_cfg)
    assert rep["base_sha"] == "a" * 40
    assert "aaaaaaaaaa" in rep["markdown_report"]

    # Non-parsable non-sensitive file -> unassessed (not "none")
    (tmp_path / "notes.xyz").write_text("hello\n", encoding="utf-8")
    diff_unknown = PRDiff(
        pr=PRInfo("o", "r", 11, "Update notes", "", "main", "docs"),
        files=[ChangedFile("notes.xyz", 1, 0, "@@ -0,0 +1,1 @@\n+hello\n", "added")],
    )
    impact_u = analyze_impact(diff_unknown, str(tmp_path))
    assert impact_u["risk_score"] == "unassessed"
    rep_u = format_report(diff_unknown, impact_u)
    assert "未能充分评估" in rep_u["markdown_report"]

    # Large PR diff truncation is surfaced explicitly
    big_files = [
        ChangedFile(f"f{i}.py", 100, 0, "@@ -0,0 +1,100 @@\n" + ("+x = 1\n" * 400), "added")
        for i in range(6)
    ]
    big_diff = PRDiff(pr=PRInfo("o", "r", 12, "Big PR", "", "main", "big"), files=big_files)
    big_rep = format_report(big_diff, impact_u)
    assert big_rep["diff_truncated"] is True
    assert len(big_rep["diff_omitted_files"]) >= 1
    assert "覆盖约" in big_rep["markdown_report"]


def test_p2_8_module_top_level_calls_preserved_and_class_does_not_steal_method_calls(tmp_path: Path):
    (tmp_path / "app.py").write_text(
        "def init_app():\n    return 1\n\n"
        "def method_helper():\n    return 2\n\n"
        "class Service:\n"
        "    def work(self):\n"
        "        return method_helper()\n\n"
        "app = init_app()\n",
        encoding="utf-8",
    )
    nodes = parse_repo(str(tmp_path))
    mod_nodes = [n for n in nodes if n.type == "module"]
    assert len(mod_nodes) == 1
    assert "init_app" in mod_nodes[0].calls
    assert "method_helper" not in mod_nodes[0].calls

    cls_node = next(n for n in nodes if n.type == "class" and n.name == "Service")
    work_node = next(n for n in nodes if n.type == "method" and n.name == "work")
    assert "method_helper" in work_node.calls
    assert "method_helper" not in cls_node.calls


def test_p2_9_non_git_cache_key_changes_when_file_content_changes(tmp_path: Path):
    f = tmp_path / "mod.py"
    f.write_text("def f():\n    return 1\n", encoding="utf-8")
    rev1 = _repo_revision(str(tmp_path))
    k1 = _cache_key("local", str(tmp_path), "q", Settings(), None, None)

    time.sleep(0.02)
    f.write_text("def f():\n    return 999999\n", encoding="utf-8")
    rev2 = _repo_revision(str(tmp_path))
    k2 = _cache_key("local", str(tmp_path), "q", Settings(), None, None)
    assert rev1 != rev2
    assert k1 != k2


def test_phase2_task_persistence_delete_error_and_models_availability(monkeypatch, tmp_path: Path):
    store = ConversationStore(str(tmp_path / "t.db"))
    store.create_task("run1", "demo", 10.0)
    store.update_task("run1", status="running")
    for i in range(5):
        store.create_task(f"done{i}", "demo", 20.0 + i)
        store.update_task(f"done{i}", status="done", finished_at=30.0 + i)

    # Pruning finished tasks keeps only 2 finished and NEVER evicts running task
    pruned = store.prune_finished_tasks(keep=2)
    assert pruned == 3
    assert store.get_task("run1")["status"] == "running"

    # Restart recovery marks interrupted running tasks as failed
    assert store.fail_interrupted_tasks(100.0) == 1
    assert store.get_task("run1")["status"] == "failed"

    client = TestClient(app)
    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path / "repos"))
    monkeypatch.setattr(web_main.settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(web_main, "_history", store)

    # Delete repo reports partial_delete (500) when disk removal fails
    repo_dir = tmp_path / "repos" / "stuck"
    repo_dir.mkdir(parents=True)
    monkeypatch.setattr(web_main.shutil, "rmtree", lambda p: (_ for _ in ()).throw(PermissionError("locked")))
    dresp = client.delete("/repos/stuck")
    assert dresp.status_code == 500
    body = dresp.json()
    assert body["status"] == "partial_delete"
    assert "error:" in body["cleanup"]["disk"]

    # /models marks available=False when gateway is unreachable
    web_main._MODELS_CACHE["ts"] = 0.0
    web_main._MODELS_CACHE["models"] = []
    monkeypatch.setattr(web_main.httpx, "Client", lambda **kw: (_ for _ in ()).throw(RuntimeError("conn refused")))
    mresp = client.get("/models")
    assert mresp.status_code == 200
    mdata = mresp.json()
    assert mdata["available"] is False
    assert mdata["source"] == "fallback"
    assert mdata["error"]
