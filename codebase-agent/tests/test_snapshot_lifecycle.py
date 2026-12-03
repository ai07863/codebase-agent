"""Regression tests for durable snapshot publishing, restart consistency,
in-flight query snapshot leasing, branch-preserving safe refresh, incremental
vector reuse across blue-green collections, and Git diff path decoding."""

import json
import subprocess
import threading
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
from analysis.pr_diff import PRDiff, PRInfo, _parse_diff, diff_between_commits
from web.main import app
from web.models import AnalyzeRequest
from web.store import ConversationStore


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def _init_git_repo(repo: Path, files: dict[str, str], msg: str = "init", branch: str = "main") -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", branch)
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


class _MemCollection:
    def __init__(self, name: str):
        self.name = name
        self.docs: dict[str, dict] = {}
        self.dropped = False

    def _ensure_alive(self):
        if self.dropped:
            raise RuntimeError(f"Collection {self.name} was deleted")

    def get(self, ids=None, include=None):
        self._ensure_alive()
        keys = list(self.docs.keys()) if ids is None else [i for i in ids if i in self.docs]
        out: dict = {"ids": keys}
        if include is None or "metadatas" in include:
            out["metadatas"] = [self.docs[k]["meta"] for k in keys]
        if include is not None and "embeddings" in include:
            out["embeddings"] = [self.docs[k]["emb"] for k in keys]
        return out

    def upsert(self, ids, embeddings, metadatas):
        self._ensure_alive()
        for i, cid in enumerate(ids):
            self.docs[cid] = {"emb": list(embeddings[i]), "meta": dict(metadatas[i])}

    def delete(self, ids):
        self._ensure_alive()
        for cid in ids:
            self.docs.pop(cid, None)

    def count(self):
        self._ensure_alive()
        return len(self.docs)

    def query(self, query_embeddings, n_results=5):
        self._ensure_alive()
        items = list(self.docs.items())[:n_results]
        return {
            "ids": [[cid for cid, _ in items]],
            "metadatas": [[v["meta"] for _, v in items]],
            "distances": [[0.1 for _ in items]],
        }


class _MemChroma:
    def __init__(self):
        self.collections: dict[str, _MemCollection] = {}

    def get_or_create_collection(self, name: str, metadata=None):
        col = self.collections.get(name)
        if col is None:
            col = _MemCollection(name)
            self.collections[name] = col
        return col

    def delete_collection(self, name: str):
        col = self.collections.pop(name, None)
        if col is not None:
            col.dropped = True

    def list_collections(self):
        return list(self.collections.keys())


class _CountingEmbedder:
    def __init__(self, model_name: str = "test-embed-v1"):
        self.model_name = model_name
        self.calls = 0
        self.encoded_texts: list[str] = []

    def encode(self, texts):
        self.calls += 1
        self.encoded_texts.extend(texts)
        return [[float(len(t) % 10) / 10.0, 0.5, 0.25] for t in texts]


def _setup_env(tmp_path: Path, monkeypatch):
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
    chroma = _MemChroma()
    embedder = _CountingEmbedder()
    monkeypatch.setattr(vs_mod, "_get_client", lambda _d: chroma)
    monkeypatch.setattr(web_main, "_embedder", embedder)
    return chroma, embedder


# ---------------------------------------------------------------------------
# P1-1 & P1-2: Failed manifest write must preserve old index & restart cleanly
# ---------------------------------------------------------------------------

def test_p1_1_and_p1_2_manifest_write_failure_and_restart_keep_v1_consistent(tmp_path: Path, monkeypatch):
    chroma, _embedder = _setup_env(tmp_path, monkeypatch)
    repo = tmp_path / "restart_proj"
    c1 = _init_git_repo(repo, {"svc.py": "def v1_handler():\n    return 'FROM_V1'\n"}, "v1")

    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200
    st1 = client.get("/repos/restart_proj/index-status").json()
    snap1 = st1["active_snapshot_id"]
    col1 = st1["active_collection"]
    assert col1 in chroma.collections

    # Advance disk repo to v2 with a brand-new symbol, then simulate PermissionError on manifest save
    time.sleep(0.02)
    (repo / "svc.py").write_text("def v2_handler():\n    return 'FROM_V2'\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "v2")

    real_save_manifest = web_main.save_published_manifest

    def _deny_manifest(*args, **kwargs):
        raise PermissionError("Simulated disk permission denied on published manifest")

    monkeypatch.setattr(web_main, "save_published_manifest", _deny_manifest)
    with pytest.raises(PermissionError, match="permission denied"):
        client.post("/repos/analyze", json={"local_path": str(repo), "refresh": True})

    # Restore real manifest saver and verify old collection was NOT deleted
    monkeypatch.setattr(web_main, "save_published_manifest", real_save_manifest)
    assert col1 in chroma.collections
    assert list(chroma.collections.keys()) == [col1]

    # Simulate full service restart by wiping all in-memory index structures
    web_main._indexes.clear()
    web_main._cache.clear()
    web_main._snapshots.clear()
    web_main._handles.clear()

    # Disk currently has v2_handler, but recovered snapshot MUST serve 100% consistent v1 (AST + vector + commit + snippet)!
    dbg = client.post("/repos/restart_proj/search/debug", json={"query": "v1_handler", "k": 5}).json()
    assert dbg["snapshot_id"] == snap1
    assert dbg["commit_sha"] == c1
    assert any(h["name"] == "v1_handler" for h in dbg["ast"])
    assert any(h["name"] == "v1_handler" for h in dbg["vector"])
    assert not any(h["name"] == "v2_handler" for h in dbg["ast"])

    # Query citation must also bind v1 commit and v1 source snippet (not v2 from working tree)
    monkeypatch.setattr(rl, "_open_cache", lambda _s: None)
    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(rl, "_run_react_chat", lambda *a, **kw: ("answer v1", 5, 5, 0))
    q_resp = client.post("/repos/restart_proj/query", json={"question": "how does v1_handler work?"})
    assert q_resp.status_code == 200
    qb = q_resp.json()
    assert qb["snapshot_id"] == snap1
    assert qb["commit_sha"] == c1
    assert qb["citations"]
    assert "FROM_V1" in qb["citations"][0]["snippet"]
    assert "FROM_V2" not in qb["citations"][0]["snippet"]


def test_p1_2_corrupted_snapshot_nodes_rebuilds_consistently_instead_of_mixing(tmp_path: Path, monkeypatch):
    chroma, _embedder = _setup_env(tmp_path, monkeypatch)
    repo = tmp_path / "corrupt_proj"
    _init_git_repo(repo, {"svc.py": "def v1_only():\n    return 1\n"}, "v1")

    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200
    st1 = client.get("/repos/corrupt_proj/index-status").json()
    snap1 = st1["active_snapshot_id"]

    # Update disk to v2 and delete snapshot v1's immutable AST file to simulate incomplete recovery state
    time.sleep(0.02)
    (repo / "svc.py").write_text("def v2_only():\n    return 2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "v2")
    c2 = _git(repo, "rev-parse", "HEAD")
    rc.remove_snapshot_nodes(repo, web_main.settings.repo_cache_dir, snap1)

    # Clear memory (restart) -> must detect incomplete v1 and rebuild a consistent v2 snapshot
    web_main._indexes.clear()
    web_main._cache.clear()
    web_main._snapshots.clear()
    web_main._handles.clear()

    dbg = client.post("/repos/corrupt_proj/search/debug", json={"query": "v2_only", "k": 5}).json()
    assert dbg["snapshot_id"] != snap1
    assert dbg["commit_sha"] == c2
    assert any(h["name"] == "v2_only" for h in dbg["ast"])
    assert any(h["name"] == "v2_only" for h in dbg["vector"])
    assert not any(h["name"] == "v1_only" for h in dbg["vector"])


# ---------------------------------------------------------------------------
# P1-Concurrency: In-flight streaming query finishes cleanly on old snapshot
#                 even while repository refreshes to v2 mid-stream
# ---------------------------------------------------------------------------

def test_p1_concurrent_refresh_during_streaming_query_preserves_old_snapshot_until_done(tmp_path: Path, monkeypatch):
    chroma, _embedder = _setup_env(tmp_path, monkeypatch)
    repo = tmp_path / "stream_lease_proj"
    c1 = _init_git_repo(repo, {"app.py": "def greet():\n    return 'HELLO_V1'\n"}, "v1")

    client = TestClient(app)
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200
    st1 = client.get("/repos/stream_lease_proj/index-status").json()
    snap1 = st1["active_snapshot_id"]
    col1 = st1["active_collection"]

    monkeypatch.setattr(rl, "_open_cache", lambda _s: None)

    round1_entered = threading.Event()
    proceed_to_tools = threading.Event()
    tool_outputs_seen: list[str] = []
    call_idx = {"n": 0}

    def _stream_create(**kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            round1_entered.set()
            assert proceed_to_tools.wait(timeout=5.0)
            tcs = [
                SimpleNamespace(
                    index=0, id="tc_read",
                    function=SimpleNamespace(name="read_file", arguments='{"file_path": "app.py", "start_line": 1, "end_line": 10}'),
                ),
                SimpleNamespace(
                    index=1, id="tc_search",
                    function=SimpleNamespace(name="search_code", arguments='{"query": "greet"}'),
                ),
            ]
            return iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=tcs), finish_reason=None)]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="tool_calls")]),
            ])
        for m in kwargs["messages"]:
            if m.get("role") == "tool":
                tool_outputs_seen.append(m.get("content", ""))
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Done on v1", tool_calls=None), finish_reason="stop")]),
        ])

    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_stream_create))
    ))

    stream_result: dict = {}

    def _run_stream():
        resp = client.post("/repos/stream_lease_proj/query/stream", json={"question": "explain greet"})
        stream_result["status_code"] = resp.status_code
        stream_result["text"] = resp.text

    t = threading.Thread(target=_run_stream)
    t.start()
    assert round1_entered.wait(timeout=5.0)

    # While streaming query is mid-flight, update repo to v2 and publish v2 snapshot!
    time.sleep(0.02)
    (repo / "app.py").write_text("def greet():\n    return 'HELLO_V2'\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "v2")
    c2 = _git(repo, "rev-parse", "HEAD")
    r_ref = client.post("/repos/analyze", json={"local_path": str(repo), "refresh": True})
    assert r_ref.status_code == 200
    st2 = client.get("/repos/stream_lease_proj/index-status").json()
    col2 = st2["active_collection"]
    assert st2["active_commit_sha"] == c2
    assert col2 != col1

    # Old collection col1 MUST still be alive while the in-flight query holds its lease!
    assert col1 in chroma.collections
    assert chroma.collections[col1].dropped is False

    # Let the in-flight streaming query execute its read_file & search_code tools and finish
    proceed_to_tools.set()
    t.join(timeout=10.0)
    assert not t.is_alive()
    assert stream_result["status_code"] == 200

    # Tool calls during the v1 stream MUST have read v1 source (HELLO_V1) and NOT v2 (HELLO_V2)!
    assert any("HELLO_V1" in out for out in tool_outputs_seen)
    assert not any("HELLO_V2" in out for out in tool_outputs_seen)

    # Parse SSE done event and confirm snapshot/commit/citations stayed bound to v1
    done_ev = None
    for chunk in stream_result["text"].split("\n\n"):
        if chunk.startswith("data: "):
            ev = json.loads(chunk[6:])
            if ev.get("type") == "done":
                done_ev = ev
    assert done_ev is not None
    assert done_ev["status"] == "completed"
    assert done_ev["snapshot_id"] == snap1
    assert done_ev["commit_sha"] == c1

    # Now that the in-flight lease has been released, col1 MUST be reclaimed automatically!
    assert col1 not in chroma.collections
    assert col2 in chroma.collections


# ---------------------------------------------------------------------------
# P1-3: Refresh preserves tracked branch & refuses silent reset --hard
# ---------------------------------------------------------------------------

def test_p1_3_refresh_tracks_release_branch_and_blocks_dirty_or_diverged_overwrite(tmp_path: Path, monkeypatch):
    _setup_env(tmp_path, monkeypatch)
    origin = tmp_path / "origin_br"
    _init_git_repo(origin, {"app.py": "def on_main():\n    return 'main1'\n"}, "main1", branch="main")
    _git(origin, "checkout", "-q", "-b", "release")
    (origin / "app.py").write_text("def on_release():\n    return 'rel1'\n", encoding="utf-8")
    _git(origin, "commit", "-q", "-am", "rel1")
    _git(origin, "checkout", "-q", "main")
    (origin / "app.py").write_text("def on_main_v2():\n    return 'main2'\n", encoding="utf-8")
    _git(origin, "commit", "-q", "-am", "main2")

    # Bypass host allowlist for local origin path
    monkeypatch.setattr(web_main, "parse_repo_url", lambda url, allowed_hosts=None: "branch_repo")
    monkeypatch.setattr(web_main, "_reject_origin_mismatch", lambda d, u: None)

    client = TestClient(app)
    # 1. Analyze release branch explicitly
    r1 = client.post("/repos/analyze", json={"repo_url": str(origin), "branch": "release"})
    assert r1.status_code == 200
    managed = Path(web_main.settings.repos_dir) / "branch_repo"
    assert web_main._current_git_branch(managed) == "release"

    # Push a new commit to release while origin HEAD stays on main
    _git(origin, "checkout", "-q", "release")
    (origin / "app.py").write_text("def on_release_v2():\n    return 'rel2'\n", encoding="utf-8")
    _git(origin, "commit", "-q", "-am", "rel2")
    rel2_sha = _git(origin, "rev-parse", "HEAD")
    _git(origin, "checkout", "-q", "main")

    # Refresh WITHOUT specifying branch -> must stay on release and advance to rel2_sha (NOT main!)
    r2 = client.post("/repos/analyze", json={"repo_url": str(origin), "refresh": True})
    assert r2.status_code == 200
    assert _git(managed, "rev-parse", "HEAD") == rel2_sha
    assert web_main._current_git_branch(managed) == "release"
    assert "on_release_v2" in (managed / "app.py").read_text(encoding="utf-8")

    # 2. Dirty working tree must return 409 and preserve local edit
    (managed / "app.py").write_text("def local_uncommitted():\n    return 'keep'\n", encoding="utf-8")
    r_dirty = client.post("/repos/analyze", json={"repo_url": str(origin), "refresh": True})
    assert r_dirty.status_code == 409
    assert "local_uncommitted" in (managed / "app.py").read_text(encoding="utf-8")

    # Restore clean file, then create true divergence (local commit + remote release commit)
    _git(managed, "checkout", "--", "app.py")
    (managed / "local_only.py").write_text("def local_div():\n    return 1\n", encoding="utf-8")
    _git(managed, "add", "local_only.py")
    _git(managed, "commit", "-q", "-m", "local diverged commit")
    diverged_sha = _git(managed, "rev-parse", "HEAD")

    _git(origin, "checkout", "-q", "release")
    (origin / "remote_only.py").write_text("def remote_div():\n    return 3\n", encoding="utf-8")
    _git(origin, "add", "remote_only.py")
    _git(origin, "commit", "-q", "-m", "remote rel3 diverged")
    rel3_sha = _git(origin, "rev-parse", "HEAD")
    _git(origin, "checkout", "-q", "main")

    # Diverged branch without force=True must return 409 and NOT run reset --hard
    r_div = client.post("/repos/analyze", json={"repo_url": str(origin), "refresh": True})
    assert r_div.status_code == 409
    assert _git(managed, "rev-parse", "HEAD") == diverged_sha

    # Explicit force=True is allowed to overwrite
    r_force = client.post("/repos/analyze", json={"repo_url": str(origin), "refresh": True, "force": True})
    assert r_force.status_code == 200
    assert _git(managed, "rev-parse", "HEAD") == rel3_sha


# ---------------------------------------------------------------------------
# P2-1: Incremental vector reuse across versioned snapshots
# ---------------------------------------------------------------------------

def test_p2_1_incremental_vector_reuse_encodes_zero_on_noop_and_delta_on_single_file(tmp_path: Path, monkeypatch):
    _chroma, embedder = _setup_env(tmp_path, monkeypatch)
    repo = tmp_path / "inc_vec_repo"
    repo.mkdir()
    (repo / "a.py").write_text("def func_a():\n    return 'a1'\n", encoding="utf-8")
    (repo / "b.py").write_text("def func_b():\n    return 'b1'\n", encoding="utf-8")

    client = TestClient(app)
    # Initial build: encodes both chunks
    assert client.post("/repos/analyze", json={"local_path": str(repo)}).status_code == 200
    st1 = client.get("/repos/inc_vec_repo/index-status").json()
    assert st1["embedded_chunks"] == 2
    assert st1["reused_chunks"] == 0
    assert embedder.calls == 1

    # No-op refresh: 0 chunks re-encoded, all 2 chunks copied from previous snapshot!
    embedder.calls = 0
    embedder.encoded_texts.clear()
    assert client.post("/repos/analyze", json={"local_path": str(repo), "refresh": True}).status_code == 200
    st2 = client.get("/repos/inc_vec_repo/index-status").json()
    assert st2["embedded_chunks"] == 0
    assert st2["reused_chunks"] == 2
    assert embedder.calls == 0

    # Single-file edit: ONLY b.py chunk is re-encoded, a.py chunk is reused!
    time.sleep(0.02)
    (repo / "b.py").write_text("def func_b():\n    return 'b2_changed'\n", encoding="utf-8")
    embedder.calls = 0
    embedder.encoded_texts.clear()
    assert client.post("/repos/analyze", json={"local_path": str(repo), "refresh": True}).status_code == 200
    st3 = client.get("/repos/inc_vec_repo/index-status").json()
    assert st3["embedded_chunks"] == 1
    assert st3["reused_chunks"] == 1
    assert embedder.calls == 1
    assert any("b2_changed" in txt for txt in embedder.encoded_texts)
    assert not any("func_a" in txt for txt in embedder.encoded_texts)


# ---------------------------------------------------------------------------
# P2-2: Git C-quoted Chinese paths, rename to a/ subdir & pinned commit diff
# ---------------------------------------------------------------------------

def test_p2_2_git_quoted_chinese_paths_rename_to_a_subdir_and_commit_diff(tmp_path: Path):
    # 1. C-quoted Chinese filename & pure rename into real "a/" subdirectory
    raw_diff = "\n".join([
        'diff --git "a/\\344\\270\\255\\346\\226\\207.py" "b/\\344\\270\\255\\346\\226\\207.py"',
        '--- "a/\\344\\270\\255\\346\\226\\207.py"',
        '+++ "b/\\344\\270\\255\\346\\226\\207.py"',
        "@@ -1,2 +1,2 @@",
        " def cn_fn():",
        "-    return 1",
        "+    return 2",
        "diff --git a/old.py b/a/sub.py",
        "similarity index 100%",
        "rename from old.py",
        "rename to a/sub.py",
    ])
    parsed = _parse_diff(raw_diff)
    assert len(parsed) == 2
    assert parsed[0].path == "中文.py"
    assert parsed[1].status == "renamed"
    assert parsed[1].previous_path == "old.py"
    assert parsed[1].path == "a/sub.py"  # MUST keep real "a/" subdirectory!

    # 2. Match Chinese path in AST & verify rename + deletion impact accuracy
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    base_dir.mkdir()
    head_dir.mkdir()
    (base_dir / "中文.py").write_text("def cn_fn():\n    return 1\n", encoding="utf-8")
    (base_dir / "old.py").write_text("def keep_me():\n    return 1\n\ndef drop_me():\n    return 2\n", encoding="utf-8")

    (head_dir / "中文.py").write_text("def cn_fn():\n    return 2\n", encoding="utf-8")
    (head_dir / "a").mkdir()
    (head_dir / "a" / "sub.py").write_text("def keep_me():\n    return 1\n", encoding="utf-8")

    pr = PRInfo(owner="o", repo="r", number=42, title="CN + rename", description="",
                base_branch="main", head_branch="feat", base_sha="1111111", head_sha="2222222")
    impact = analyze_impact(PRDiff(pr=pr, files=parsed), str(head_dir), base_repo_path=str(base_dir))
    assert "cn_fn" in impact["changed_functions"]
    assert "drop_me" in impact["deleted_functions"]
    assert "keep_me" not in impact["deleted_functions"]

    # 3. diff_between_commits produces diff pinned strictly to base..head even after newer commits arrive
    git_repo = tmp_path / "diff_git"
    c1 = _init_git_repo(git_repo, {"pkg.py": "def f():\n    return 1\n"}, "base")
    (git_repo / "pkg.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _git(git_repo, "commit", "-q", "-am", "pr head")
    c2 = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "extra.py").write_text("def later():\n    return 3\n", encoding="utf-8")
    _git(git_repo, "add", "extra.py")
    _git(git_repo, "commit", "-q", "-m", "later push")

    pinned_files = diff_between_commits(git_repo, c1, c2)
    assert pinned_files is not None
    assert [f.path for f in pinned_files] == ["pkg.py"]


def test_final_tool_synthesis_flattens_history_and_rejects_empty_response(tmp_path: Path, monkeypatch):
    repo = tmp_path / "synth_repo"
    repo.mkdir()
    (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    from code_parser.ast_parser import parse_repo
    from config.settings import Settings
    from retrieval.ast_index import ASTIndex

    nodes = parse_repo(str(repo))
    ast_idx = ASTIndex(nodes)
    cfg = Settings(llm_api_key="k", llm_base_url="http://localhost:9999/v1")
    monkeypatch.setattr(rl, "_open_cache", lambda _s: None)

    # 1. Model calls tools in round 1 & 2 -> round 3 MUST receive flattened synthesis prompt (no tool_calls history)
    round_msgs: list[list[dict]] = []

    def _chat_create(**kwargs):
        round_msgs.append([dict(m) for m in kwargs["messages"]])
        n = len(round_msgs)
        if n <= 2:
            tc = SimpleNamespace(
                id=f"c_{n}",
                function=SimpleNamespace(name="find_callers", arguments='{"symbol": "alpha"}'),
            )
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content="", tool_calls=[tc]))],
            )
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=15),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Synthesized answer.", tool_calls=None))],
        )

    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_chat_create))
    ))
    trace: dict = {}
    ans = rl.process_query("explain alpha", str(repo), None, ast_idx, _CountingEmbedder(), cfg, trace=trace)
    assert ans == "Synthesized answer."
    assert trace["llm_ok"] is True
    assert len(round_msgs) == 3
    assert all(m.get("role") != "tool" for m in round_msgs[2])
    assert "Additional code evidence" in round_msgs[2][-1]["content"]

    # 1b. Tool read_file results must be merged into trace["citations"] with clamped valid line ranges
    rf_calls = {"n": 0}

    def _read_file_tool_chat(**kwargs):
        rf_calls["n"] += 1
        if rf_calls["n"] == 1:
            tc = SimpleNamespace(
                id="c_rf",
                function=SimpleNamespace(name="read_file", arguments='{"file_path": "a.py", "start_line": 1, "end_line": 100}'),
            )
            return SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content="", tool_calls=[tc]))],
            )
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=15),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Read a.py ok.", tool_calls=None))],
        )

    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_read_file_tool_chat))
    ))
    trace_rf: dict = {}
    rl.process_query("inspect a.py", str(repo), None, ast_idx, _CountingEmbedder(), cfg, trace=trace_rf)
    tool_cites = [c for c in trace_rf.get("citations") or [] if c.get("source") == "tool:read_file"]
    assert len(tool_cites) == 1
    assert tool_cites[0]["file_path"] == "a.py"
    assert tool_cites[0]["start_line"] == 1 and tool_cites[0]["end_line"] == 2

    # 2. Truly empty final response must be marked failed (llm_ok=False), never completed
    def _empty_create(**kwargs):
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=0),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="", tool_calls=None))],
        )

    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_empty_create))
    ))
    trace_empty: dict = {}
    rl.process_query("explain alpha", str(repo), None, ast_idx, _CountingEmbedder(), cfg, trace=trace_empty)
    assert trace_empty["llm_ok"] is False
    assert trace_empty["status"] == "failed"
    assert trace_empty["llm_error"] == "EmptyModelResponse"


def test_live_eval_evidence_and_gate_checks_distinguish_relevance_abstention_and_failures():
    from evaluation.live_gateway_eval import evaluate_gate_checks, evaluate_qa_evidence

    case = {
        "expected_files": ["internal/api/chat.go"],
        "expected_symbols": ["registerChat"],
        "must_mention_any_groups": [["chat.go"], ["registerChat"]],
    }
    # Irrelevant citation (file exists on git, but not expected_files) -> citation_relevant MUST be False
    irrelevant = evaluate_qa_evidence(
        case,
        answer="chat.go registers registerChat",
        citations=[{"file_path": "unrelated.go", "name": "other", "snippet": "func other() {}"}],
        git_valid=1, git_total=1,
    )
    assert irrelevant["search_hit"] is False
    assert irrelevant["citation_relevant"] is False
    assert irrelevant["answer_facts_passed"] is True

    # Relevant citation + full facts -> all three layers True
    relevant = evaluate_qa_evidence(
        case,
        answer="internal/api/chat.go defines registerChat",
        citations=[{"file_path": "internal/api/chat.go", "name": "registerChat", "snippet": "func registerChat() {}"}],
        git_valid=1, git_total=1,
    )
    assert relevant["search_hit"] is True
    assert relevant["citation_relevant"] is True
    assert relevant["answer_facts_passed"] is True

    # Abstention case: correct refusal passes; hallucinated path fails
    abstain_case = {"expect_abstain": True}
    ok_abs = evaluate_qa_evidence(abstain_case, "仓库中未找到 gRPC 双向流网关或 Kubernetes Operator 实现。", [], 0, 0)
    assert ok_abs["abstained_correctly"] is True
    bad_abs = evaluate_qa_evidence(abstain_case, "它在 internal/grpc_proxy.go 实现。", [], 0, 0)
    assert bad_abs["abstained_correctly"] is False

    # Gate checks must fail if noop refresh encodes > 0, cache replay wasn't cached, or refresh wasn't mid-stream
    bad_report = {
        "indexing_benchmark": {
            "cold_build": {"embedded_chunks": 10},
            "noop_refresh": {"embedded_chunks": 1, "reused_chunks": 9},
            "single_file_delta_refresh": {"embedded_chunks": 1, "reused_chunks": 10},
        },
        "restart_consistency_check": {"manifest_failure_http_status": 200},
        "live_qa_runs": [
            {"mode": "POST_STREAM", "ttft_ms": 500, "elapsed_ms": 500, "citations_valid": 1, "citations_total": 1, "evidence": relevant},
        ],
        "cache_replay_check": {"trace_cached_is_true": False},
        "concurrent_stream_refresh": {"refresh_published_while_stream_still_generating": False},
        "real_pr_review": {"risk_score": "low", "summary_chars": 100, "stats": {"functions_affected": 1}},
    }
    gate = evaluate_gate_checks(bad_report)
    assert gate["all_passed"] is False
    for expected_fail in (
        "noop_refresh_zero_embeddings",
        "publish_failure_restart_reads_old_version",
        "streaming_true_ttft_below_total",
        "concurrent_refresh_published_mid_stream",
        "cache_hit_verified_in_trace_and_citations_match",
        "unanswerable_abstained_correctly",
    ):
        assert expected_fail in gate["failed_checks"]


# ---------------------------------------------------------------------------
# High-concurrency optimizations: singleflight, embedder LRU+lock, SQLite WAL
# ---------------------------------------------------------------------------

def test_singleflight_coalesces_concurrent_cold_queries_and_falls_back_on_leader_error(tmp_path: Path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from code_parser.ast_parser import parse_repo
    from config.settings import Settings
    from retrieval.ast_index import ASTIndex

    repo = tmp_path / "sf_repo"
    repo.mkdir()
    (repo / "mod.py").write_text("def compute():\n    return 42\n", encoding="utf-8")
    nodes = parse_repo(str(repo))
    ast_idx = ASTIndex(nodes)
    cfg = Settings(llm_api_key="k", llm_base_url="http://localhost:9999/v1")

    class _MemCache:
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

    mem_cache = _MemCache()
    monkeypatch.setattr(rl, "_open_cache", lambda _s: mem_cache)
    monkeypatch.setattr(rl, "OpenAI", lambda **kw: SimpleNamespace())

    # 1. 8 concurrent identical cold queries -> ONLY 1 upstream LLM call
    call_lock = threading.Lock()
    call_count = {"n": 0}

    def _slow_react_chat(*args, **kwargs):
        with call_lock:
            call_count["n"] += 1
        time.sleep(0.12)
        return "coalesced answer", 10, 5, 0

    monkeypatch.setattr(rl, "_run_react_chat", _slow_react_chat)
    traces = [{} for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(
            lambda i: rl.process_query(
                "what does compute return?", str(repo), None, ast_idx,
                _CountingEmbedder(), cfg, trace=traces[i], index_version="v1",
            ),
            range(8),
        ))

    assert call_count["n"] == 1
    assert all(a == "coalesced answer" for a in answers)
    assert sum(1 for tr in traces if tr.get("coalesced")) == 7
    assert sum(1 for tr in traces if not tr.get("cached")) == 1
    # Mutating one caller's citations list must not leak to another
    traces[0]["citations"].append({"file_path": "mutated.py"})
    assert all(c.get("file_path") != "mutated.py" for c in traces[1]["citations"])

    # 2. Leader failure wakes followers to retry independently (no failure propagation, no hang)
    mem_cache.clear()
    leader_entered = threading.Event()
    fail_state = {"n": 0}

    def _fail_first_then_ok(*args, **kwargs):
        with call_lock:
            fail_state["n"] += 1
            cur = fail_state["n"]
        if cur == 1:
            leader_entered.set()
            time.sleep(0.12)
            raise RuntimeError("transient upstream error")
        return "recovered answer", 8, 4, 0

    monkeypatch.setattr(rl, "_run_react_chat", _fail_first_then_ok)
    t_leader: dict = {}
    t_follower: dict = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_leader = pool.submit(
            rl.process_query, "retry question", str(repo), None, ast_idx,
            _CountingEmbedder(), cfg, trace=t_leader, index_version="v1",
        )
        assert leader_entered.wait(timeout=2.0)
        fut_follower = pool.submit(
            rl.process_query, "retry question", str(repo), None, ast_idx,
            _CountingEmbedder(), cfg, trace=t_follower, index_version="v1",
        )
        res_leader = fut_leader.result(timeout=5.0)
        res_follower = fut_follower.result(timeout=5.0)

    assert t_leader["llm_ok"] is False
    assert "不可用" in res_leader
    assert res_follower == "recovered answer"
    assert t_follower["llm_ok"] is True

    # 3. Streaming path also coalesces concurrent identical cold streams
    mem_cache.clear()
    stream_calls = {"n": 0}

    def _fake_stream_completion(*args, **kwargs):
        with call_lock:
            stream_calls["n"] += 1
        time.sleep(0.12)
        return [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="stream-", tool_calls=None), finish_reason=None)]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")]),
        ]

    monkeypatch.setattr(rl, "_create_stream_completion", _fake_stream_completion)
    s_traces = [{}, {}]

    def _consume_stream(idx: int) -> str:
        return "".join(
            ev["content"]
            for ev in rl.stream_query_events(
                "stream coalesce q", str(repo), None, ast_idx,
                _CountingEmbedder(), cfg, trace=s_traces[idx], index_version="v1",
            )
            if ev.get("type") == "chunk"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        s_answers = list(pool.map(_consume_stream, [0, 1]))
    assert stream_calls["n"] == 1
    assert s_answers == ["stream-ok", "stream-ok"]
    assert sum(1 for tr in s_traces if tr.get("coalesced")) == 1


def test_embedder_caches_single_queries_and_serializes_concurrent_calls():
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    from embedding.embedder import Embedder

    class _FakeVec:
        def __init__(self, vals):
            self._vals = vals
        def tolist(self):
            return list(self._vals)

    class _FakeModel:
        def __init__(self):
            self.calls = 0
            self.in_flight = 0
            self.max_in_flight = 0
            self._m_lock = threading.Lock()

        def encode(self, texts, normalize_embeddings=True):
            with self._m_lock:
                self.calls += 1
                self.in_flight += 1
                if self.in_flight > self.max_in_flight:
                    self.max_in_flight = self.in_flight
            try:
                time.sleep(0.025)
                return [_FakeVec([float(len(t)), 1.0]) for t in texts]
            finally:
                with self._m_lock:
                    self.in_flight -= 1

    emb = object.__new__(Embedder)
    emb.model_name = "fake"
    emb.model = _FakeModel()
    emb._encode_lock = threading.Lock()
    emb._cache_lock = threading.Lock()
    emb._query_cache = OrderedDict()

    # 1. 12 concurrent calls with the same short query -> encoded ONCE, no shared list mutation
    with ThreadPoolExecutor(max_workers=12) as pool:
        same_vecs = list(pool.map(lambda _: emb.encode(["how does router work?"]), range(12)))
    assert emb.model.calls == 1
    assert emb.model.max_in_flight == 1
    assert all(v == [[21.0, 1.0]] for v in same_vecs)
    same_vecs[0][0][0] = 999.0
    assert emb.encode(["how does router work?"]) == [[21.0, 1.0]]

    # 2. 6 concurrent calls with distinct texts -> serialized (max_in_flight == 1)
    with ThreadPoolExecutor(max_workers=6) as pool:
        distinct_vecs = list(pool.map(lambda i: emb.encode([f"distinct query #{i}"]), range(6)))
    assert len(distinct_vecs) == 6
    assert emb.model.calls == 7
    assert emb.model.max_in_flight == 1


def test_conversation_store_concurrent_reads_and_writes(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    store = ConversationStore(str(tmp_path / "concurrent_wal.db"))
    try:
        conv_ids = [store.create("repo-a", f"conv-{i}", workspace_id=f"ws-{i % 4}") for i in range(4)]

        def _worker(idx: int) -> None:
            ws = f"ws-{idx % 4}"
            cid = conv_ids[idx % 4]
            store.add_message(cid, "user", f"q-{idx}", workspace_id=ws)
            store.add_trace({"repo": "repo-a", "conversation_id": cid, "question": f"q-{idx}", "llm_ok": True}, workspace_id=ws)
            assert store.belongs_to(cid, ws) is True
            got = store.get(cid, workspace_id=ws)
            assert got is not None
            assert store.message_count(cid) >= 1
            _ = store.recent_traces(limit=10, workspace_id=ws)
            _ = store.metrics_summary(days=1, workspace_id=ws)

        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(_worker, i) for i in range(40)]
            for fut in futs:
                fut.result(timeout=10.0)

        assert sum(store.message_count(cid) for cid in conv_ids) == 40
        total_traces = sum(len(store.recent_traces(limit=100, workspace_id=f"ws-{i}")) for i in range(4))
        assert total_traces == 40
    finally:
        store.close()
