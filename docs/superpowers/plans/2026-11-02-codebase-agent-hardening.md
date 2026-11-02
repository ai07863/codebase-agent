# CodeBase Agent Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add repository path validation, sanitize rendered model output, isolate PR analysis from the shared clone, and enforce a fast retrieval regression gate in CI.

**Architecture:** A pure validation module gates every repository filesystem operation; a context-managed git worktree isolates PR analysis; the static UI delegates HTML sanitization to vendored DOMPurify; and a deterministic AST/BM25 benchmark runs without model downloads.

**Tech Stack:** Python 3.12, FastAPI, pytest, tree-sitter, ChromaDB, vanilla JavaScript, vendored DOMPurify, GitHub Actions.

## Global Constraints

- Repository directory names remain the final URL segment; two owners with the same repository name still collide.
- No new runtime Python dependency is required for the hardening work.
- DOMPurify must be served locally from `web/static/vendor/`; do not add a CDN dependency for it.
- Invalid URL or repository names return HTTP 400; missing repositories remain HTTP 404.
- PR analysis must never change the shared clone's current branch.
- The fast benchmark must run offline with no embedding model download.
- Working directory: run Python and pytest commands from `codebase-agent/`; run git commands from the worktree root with `codebase-agent/...` paths.
- Verification commands:
  - `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest -q -m "not slow" --ignore=data --ignore=.pytest_cache`
  - `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' evaluation/ci_benchmark.py --min-hit-rate 0.8`

---

### Task 1: Repository name and path validation

**Files:**
- Create: `codebase-agent/web/validation.py`
- Create: `codebase-agent/tests/test_validation.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `RepoValidationError(ValueError)`
  - `parse_repo_url(url: str) -> str`
  - `validate_repo_name(name: str) -> str`
  - `repo_path(repos_dir: str | Path, name: str) -> Path`

- [ ] **Step 1: Write the failing tests**

Create `codebase-agent/tests/test_validation.py`:

```python
from pathlib import Path

import pytest

from web.validation import (
    RepoValidationError,
    parse_repo_url,
    repo_path,
    validate_repo_name,
)


def test_parse_repo_url_returns_last_segment_without_git_suffix():
    assert parse_repo_url("https://github.com/psf/requests.git") == "requests"
    assert parse_repo_url("https://github.com/psf/requests/") == "requests"


def test_parse_repo_url_rejects_non_http_schemes():
    with pytest.raises(RepoValidationError):
        parse_repo_url("git@github.com:psf/requests.git")
    with pytest.raises(RepoValidationError):
        parse_repo_url("file:///etc/passwd")


def test_parse_repo_url_rejects_missing_repository_segment():
    with pytest.raises(RepoValidationError):
        parse_repo_url("https://github.com/psf")


def test_parse_repo_url_rejects_extra_path_segments():
    with pytest.raises(RepoValidationError):
        parse_repo_url("https://github.com/psf/requests/tree/main")


def test_validate_repo_name_accepts_common_names():
    assert validate_repo_name("requests") == "requests"
    assert validate_repo_name("my.repo_name-2") == "my.repo_name-2"


def test_validate_repo_name_rejects_traversal_and_separators():
    for name in ("", ".", "..", "../secret", "a/b", "a\\b", "/tmp/x", "C:\\tmp"):
        with pytest.raises(RepoValidationError):
            validate_repo_name(name)


def test_validate_repo_name_rejects_control_characters():
    with pytest.raises(RepoValidationError):
        validate_repo_name("repo\nname")


def test_repo_path_stays_under_repos_dir(tmp_path: Path):
    target = repo_path(tmp_path, "requests")
    assert target == (tmp_path / "requests").resolve()


def test_repo_path_rejects_escape(tmp_path: Path):
    with pytest.raises(RepoValidationError):
        repo_path(tmp_path, "../outside")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_validation.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'web.validation'`.

- [ ] **Step 3: Write minimal implementation**

Create `codebase-agent/web/validation.py`:

```python
import re
from pathlib import Path
from urllib.parse import urlparse


class RepoValidationError(ValueError):
    pass


_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def parse_repo_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RepoValidationError("Only http(s) repository URLs are supported")
    segments = [segment for segment in parsed.path.split("/") if segment]
    if len(segments) != 2:
        raise RepoValidationError("URL must be in the form https://host/owner/repository")
    name = segments[-1]
    if name.endswith(".git"):
        name = name[:-4]
    return validate_repo_name(name)


def validate_repo_name(name: str) -> str:
    if not isinstance(name, str):
        raise RepoValidationError("Repository name must be a string")
    candidate = name.strip()
    if not candidate or candidate in (".", ".."):
        raise RepoValidationError("Invalid repository name")
    if candidate != name or not _NAME_RE.fullmatch(candidate):
        raise RepoValidationError("Repository name contains unsupported characters")
    if not any(char.isalnum() for char in candidate):
        raise RepoValidationError("Repository name must contain a letter or digit")
    return candidate


def repo_path(repos_dir: str | Path, name: str) -> Path:
    root = Path(repos_dir).resolve()
    target = (root / validate_repo_name(name)).resolve()
    if target.parent != root:
        raise RepoValidationError("Repository path escapes the repositories directory")
    return target
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_validation.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add codebase-agent/web/validation.py codebase-agent/tests/test_validation.py
git commit -m "feat: validate repository names and paths"
```

### Task 2: Apply repository validation in the web API

**Files:**
- Modify: `codebase-agent/web/main.py`
- Modify: `codebase-agent/tests/test_web.py`

**Interfaces:**
- Consumes: `RepoValidationError`, `parse_repo_url`, `repo_path`, `validate_repo_name` from `web.validation`.
- Produces: no new public API; existing endpoints reject unsafe repositories with HTTP 400.

- [ ] **Step 1: Write the failing tests**

Replace `codebase-agent/tests/test_web.py` with:

```python
import base64

import pytest
from fastapi.testclient import TestClient

import web.main as web_main
from web.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _test_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(web_main.settings, "api_token", "")
    monkeypatch.setattr(web_main.settings, "auth_password", "")
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path))
    with web_main._rate_lock:
        web_main._rate_hits.clear()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_repos_returns_list():
    resp = client.get("/repos")
    assert resp.status_code == 200
    assert resp.json() == []


def test_repo_status_rejects_unsafe_name():
    resp = client.get("/repos/..%5Csecret/status")
    assert resp.status_code == 400


def test_read_file_rejects_unsafe_repo_name():
    resp = client.get("/repos/..%5Csecret/file", params={"path": "a.py"})
    assert resp.status_code == 400


def test_delete_repo_rejects_unsafe_name():
    resp = client.delete("/repos/..%5Csecret")
    assert resp.status_code == 400


def test_analyze_rejects_non_repository_url():
    resp = client.post("/repos/analyze", json={"repo_url": "file:///tmp/repo"})
    assert resp.status_code == 400


def test_basic_auth_still_challenges(monkeypatch):
    monkeypatch.setattr(web_main.settings, "auth_password", "secret")
    resp = client.get("/repos")
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"].startswith("Basic")


def test_basic_auth_accepts_configured_credentials(monkeypatch):
    monkeypatch.setattr(web_main.settings, "auth_password", "secret")
    token = base64.b64encode(b"admin:secret").decode("ascii")
    resp = client.get("/repos", headers={"Authorization": f"Basic {token}"})
    assert resp.status_code == 200
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_web.py -q`

Expected: FAIL on unsafe-name tests returning 401 or 200 instead of 400.

- [ ] **Step 3: Write minimal implementation**

Modify `codebase-agent/web/main.py`:

Add the import next to the other `web` imports:

```python
from web.validation import RepoValidationError, parse_repo_url, repo_path, validate_repo_name
```

Replace `_ensure_repo` with:

```python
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
```

In `analyze_repo`, replace the name derivation and path construction:

```python
def analyze_repo(req: AnalyzeRequest):
    repos_dir = Path(settings.repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)
    try:
        repo_name = parse_repo_url(req.repo_url)
        repo_dir = repo_path(repos_dir, repo_name)
    except RepoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
```

Keep the existing clone command. The validated URL should be passed as the URL argument, and the validated destination path should be used:

```python
    if not repo_dir.exists():
        cmd = ["git", "clone", "--depth", "1"]
        if req.branch:
            cmd.extend(["--branch", req.branch])
        cmd.extend(["--", req.repo_url, str(repo_dir)])
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise HTTPException(status_code=400, detail=f"Clone failed: {result.stderr}")
```

In `repo_status`, replace the direct path construction with `_safe_repo_path(repo_name)`.

In `delete_repo`, replace the direct path construction with `_safe_repo_path(repo_name)`.

In `list_repos`, skip directory entries whose names fail `validate_repo_name` instead of listing them. In `analyze_pr`, replace the direct repository path construction with `_safe_repo_path(repo_name)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_validation.py tests/test_web.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add codebase-agent/web/main.py codebase-agent/tests/test_web.py
git commit -m "fix: reject unsafe repository paths in web API"
```

### Task 3: Isolate PR analysis in a git worktree

**Files:**
- Create: `codebase-agent/analysis/pr_checkout.py`
- Create: `codebase-agent/tests/test_pr_checkout.py`
- Modify: `codebase-agent/web/main.py`

**Interfaces:**
- Consumes: an existing repository clone at a filesystem path.
- Produces:
  - `PRWorktreeError(RuntimeError)`
  - `PRWorktree(repo_path: str | Path, pr_number: int)` context manager yielding `Path`

- [ ] **Step 1: Write the failing tests**

Create `codebase-agent/tests/test_pr_checkout.py`:

```python
import subprocess
from pathlib import Path

import pytest

from analysis.pr_checkout import PRWorktree, PRWorktreeError


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _make_repo(tmp_path: Path) -> Path:
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _git(origin, "config", "user.email", "test@example.com")
    _git(origin, "config", "user.name", "Test")
    (origin / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    _git(origin, "add", "app.py")
    _git(origin, "commit", "-q", "-m", "initial")
    _git(origin, "update-ref", "refs/pull/7/head", "HEAD")
    shared = tmp_path / "shared"
    subprocess.run(["git", "clone", "-q", str(origin), str(shared)], check=True)
    return shared


def test_pr_worktree_checks_out_pr_head_without_moving_shared_branch(tmp_path: Path):
    shared = _make_repo(tmp_path)
    before = _git(shared, "rev-parse", "--abbrev-ref", "HEAD")
    with PRWorktree(shared, 7) as worktree:
        assert (worktree / "app.py").exists()
        assert _git(shared, "rev-parse", "--abbrev-ref", "HEAD") == before
    assert not worktree.exists()


def test_pr_worktree_raises_for_missing_pr(tmp_path: Path):
    shared = _make_repo(tmp_path)
    with pytest.raises(PRWorktreeError):
        with PRWorktree(shared, 999):
            pass
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_pr_checkout.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'analysis.pr_checkout'`.

- [ ] **Step 3: Write minimal implementation**

Create `codebase-agent/analysis/pr_checkout.py`:

```python
import logging
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


logger = logging.getLogger("codebase-agent.pr")


class PRWorktreeError(RuntimeError):
    pass


@contextmanager
def PRWorktree(repo_path: str | Path, pr_number: int) -> Iterator[Path]:
    repo = Path(repo_path).resolve()
    worktree_parent = Path(tempfile.mkdtemp(prefix="codebase-agent-pr-"))
    worktree = worktree_parent / f"pr-{pr_number}"
    created = False
    try:
        fetch = subprocess.run(
            ["git", "-C", str(repo), "fetch", "--depth", "1", "origin", f"refs/pull/{pr_number}/head"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if fetch.returncode != 0:
            raise PRWorktreeError(fetch.stderr.strip() or "Failed to fetch PR head")
        add = subprocess.run(
            ["git", "-C", str(repo), "worktree", "add", "--detach", str(worktree), "FETCH_HEAD"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if add.returncode != 0:
            raise PRWorktreeError(add.stderr.strip() or "Failed to create worktree")
        created = True
        yield worktree
    finally:
        if created:
            remove = subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(worktree)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if remove.returncode != 0:
                logger.warning("worktree remove failed: %s", remove.stderr)
        shutil.rmtree(worktree_parent, ignore_errors=True)
```

Modify `codebase-agent/web/main.py`:

Remove the `_checkout_pr_head` function. In `analyze_pr`, validate `pr_info.owner` and `pr_info.repo` with `validate_repo_name`, use `repo_dir = _safe_repo_path(pr_info.repo)`, and pass `repo_dir` to `PRWorktree`. Then replace its use in `analyze_pr`:

```python
    try:
        diff = fetch_pr_diff(req.pr_url, req.github_token)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch PR diff: {exc}") from exc

    try:
        with PRWorktree(repo_dir, pr_info.number) as worktree:
            report = generate_report(diff, str(worktree), settings)
    except PRWorktreeError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to check out PR head: {exc}") from exc
    return PRResponse(**report)
```

Add the import:

```python
from analysis.pr_checkout import PRWorktree, PRWorktreeError
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_pr_checkout.py tests/test_analysis.py tests/test_web.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add codebase-agent/analysis/pr_checkout.py codebase-agent/web/main.py codebase-agent/tests/test_pr_checkout.py
git commit -m "fix: analyze pull requests in isolated worktrees"
```

### Task 4: Sanitize rendered HTML with vendored DOMPurify

**Files:**
- Create: `codebase-agent/web/static/vendor/dompurify.min.js`
- Modify: `codebase-agent/web/static/index.html`
- Create: `codebase-agent/tests/test_frontend_sanitization.py`

**Interfaces:**
- Consumes: `window.DOMPurify`.
- Produces: `sanitizeHtml(html: string) -> string` that never returns executable HTML when DOMPurify is missing.

- [ ] **Step 1: Write the failing test**

Create `codebase-agent/tests/test_frontend_sanitization.py`:

```python
from pathlib import Path


INDEX = Path(__file__).resolve().parents[1] / "web" / "static" / "index.html"
DOMPURIFY = Path(__file__).resolve().parents[1] / "web" / "static" / "vendor" / "dompurify.min.js"


def test_dompurify_is_served_locally():
    assert DOMPURIFY.is_file()
    assert DOMPURIFY.stat().st_size > 1000


def test_index_loads_local_dompurify_before_inline_scripts():
    html = INDEX.read_text(encoding="utf-8")
    assert "/ui/vendor/dompurify.min.js" in html
    assert html.index("dompurify.min.js") < html.index("<script>")


def test_render_answer_uses_dompurify():
    html = INDEX.read_text(encoding="utf-8")
    assert "DOMPurify.sanitize" in html
    assert "USE_PROFILES" in html


def test_mermaid_svg_is_sanitized():
    html = INDEX.read_text(encoding="utf-8")
    assert "sanitizeHtml(svg)" in html
    assert "securityLevel: 'strict'" in html
```

- [ ] **Step 2: Run test to verify it fails**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_frontend_sanitization.py -q`

Expected: FAIL because DOMPurify and the sanitization calls are missing.

- [ ] **Step 3: Implement**

Download DOMPurify 3.x from npm and vendor only `purify.min.js` at `codebase-agent/web/static/vendor/dompurify.min.js`. From the worktree root, run:

```powershell
$tmp = Join-Path $env:TEMP ("dompurify-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
Push-Location $tmp
npm pack dompurify@3
$tgz = Get-ChildItem dompurify-*.tgz | Select-Object -First 1
tar -xf $tgz.FullName
Copy-Item package/dist/purify.min.js '<worktree>/codebase-agent/web/static/vendor/dompurify.min.js'
Pop-Location
Remove-Item -Recurse -Force $tmp
```

Use the official minified browser build; do not edit it. If network access is unavailable, stop and ask the user to provide the file rather than replacing it with a stub.

Modify `codebase-agent/web/static/index.html`:

Add before the Mermaid and Marked script tags:

```html
<script src="/ui/vendor/dompurify.min.js"></script>
```

Change Mermaid initialization:

```javascript
if (window.mermaid) { mermaid.initialize({ startOnLoad: false, theme: 'dark', securityLevel: 'strict' }); }
```

Replace `sanitizeHtml` with:

```javascript
function escapeHtml(text) {
  return String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function sanitizeHtml(html) {
  if (!window.DOMPurify) return escapeHtml(html);
  try {
    return DOMPurify.sanitize(html, {
      USE_PROFILES: { html: true, svg: true, svgFilters: true }
    });
  } catch (e) {
    console.error('sanitize failed', e);
    return escapeHtml(html);
  }
}
```

In `renderMermaidBlocks`, replace `holder.innerHTML = svg;` with `holder.innerHTML = sanitizeHtml(svg);`.

In `openDiagram`, replace `body.innerHTML = svg;` with `body.innerHTML = sanitizeHtml(svg);`.

- [ ] **Step 4: Run test to verify it passes**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_frontend_sanitization.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add codebase-agent/web/static/index.html codebase-agent/web/static/vendor/dompurify.min.js codebase-agent/tests/test_frontend_sanitization.py
git commit -m "fix: sanitize rendered answers with DOMPurify"
```

### Task 5: Add the offline retrieval regression gate

**Files:**
- Create: `codebase-agent/evaluation/ci_benchmark.py`
- Create: `codebase-agent/evaluation/data/ci_smoke.json`
- Create: `codebase-agent/tests/test_ci_benchmark.py`
- Modify: `.github/workflows/ci.yml`
- Modify: `codebase-agent/README.md`

**Interfaces:**
- Consumes: `ASTIndex`, `BM25Index`, `CodeNode`.
- Produces:
  - `load_dataset(path: str | Path) -> dict`
  - `evaluate(raw_nodes: list[dict], cases: list[dict], k: int = 3) -> dict`
  - CLI `--min-hit-rate` exits non-zero below the threshold.

- [ ] **Step 1: Write the failing tests**

Create `codebase-agent/tests/test_ci_benchmark.py`:

```python
from pathlib import Path

from evaluation.ci_benchmark import evaluate, load_dataset


DATA = Path(__file__).resolve().parents[1] / "evaluation" / "data" / "ci_smoke.json"


def test_ci_benchmark_meets_smoke_threshold():
    dataset = load_dataset(DATA)
    result = evaluate(dataset["nodes"], dataset["cases"], k=3)
    assert result["top_k_hit_rate"] >= 0.8


def test_ci_benchmark_reports_misses():
    dataset = load_dataset(DATA)
    result = evaluate(dataset["nodes"], dataset["cases"], k=1)
    assert result["total"] == len(dataset["cases"])
    assert all("hit" in detail for detail in result["details"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_ci_benchmark.py -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'evaluation.ci_benchmark'`.

- [ ] **Step 3: Implement the benchmark**

Create `codebase-agent/evaluation/data/ci_smoke.json`:

```json
{
  "nodes": [
    {"node_id": "app:create_app:1", "type": "function", "name": "create_app", "file_path": "app.py", "start_line": 1, "end_line": 12, "signature": "def create_app():", "docstring": "Build and configure the FastAPI application", "calls": ["load_routes", "configure_middleware"], "body": "def create_app():\n    app = load_routes()\n    configure_middleware(app)\n    return app"},
    {"node_id": "routes:load_routes:1", "type": "function", "name": "load_routes", "file_path": "routes.py", "start_line": 1, "end_line": 8, "signature": "def load_routes():", "docstring": "Register HTTP routes and route handlers", "calls": [], "body": "def load_routes():\n    return ROUTES"},
    {"node_id": "auth:verify_token:1", "type": "function", "name": "verify_token", "file_path": "auth.py", "start_line": 1, "end_line": 10, "signature": "def verify_token(token):", "docstring": "Verify an access token and return claims", "calls": [], "body": "def verify_token(token):\n    return decode(token)"},
    {"node_id": "store:save_message:1", "type": "function", "name": "save_message", "file_path": "store.py", "start_line": 1, "end_line": 9, "signature": "def save_message(message):", "docstring": "Persist chat messages to SQLite", "calls": [], "body": "def save_message(message):\n    conn.execute(INSERT, message)"}
  ],
  "cases": [
    {"question": "where is create_app defined", "source_file": "app.py"},
    {"question": "how are routes registered", "source_file": "routes.py"},
    {"question": "how is an access token verified", "source_file": "auth.py"},
    {"question": "where are chat messages persisted", "source_file": "store.py"},
    {"question": "load_routes", "source_file": "routes.py"}
  ]
}
```

Create `codebase-agent/evaluation/ci_benchmark.py`:

```python
import argparse
import json
import sys
from pathlib import Path

from code_parser.ast_parser import CodeNode
from retrieval.ast_index import ASTIndex


def load_dataset(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _nodes(raw_nodes: list[dict]) -> list[CodeNode]:
    return [CodeNode(**node) for node in raw_nodes]


def evaluate(raw_nodes: list[dict], cases: list[dict], k: int = 3) -> dict:
    nodes = _nodes(raw_nodes)
    ast_index = ASTIndex(nodes)
    hits = 0
    details = []
    for case in cases:
        question = case["question"]
        expected = case["source_file"]
        merged: dict[str, object] = {}
        for result in list(ast_index.search_by_name(question)) + list(ast_index.bm25.search(question, k)):
            merged.setdefault(result.node_id, result)
        ranked = list(merged.values())[:k]
        hit = any(result.file_path.replace("\\", "/") == expected for result in ranked)
        hits += 1 if hit else 0
        details.append({
            "question": question,
            "expected": expected,
            "hit": hit,
            "retrieved": [result.file_path for result in ranked],
        })
    total = len(cases)
    return {
        "k": k,
        "total": total,
        "hits": hits,
        "top_k_hit_rate": hits / total if total else 0.0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline retrieval smoke benchmark")
    parser.add_argument("--data", default=str(Path(__file__).parent / "data" / "ci_smoke.json"))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-hit-rate", type=float, default=None)
    args = parser.parse_args()
    dataset = load_dataset(args.data)
    result = evaluate(dataset["nodes"], dataset["cases"], k=args.k)
    print(f"Top-{result['k']} hit rate: {result['top_k_hit_rate']:.2%} ({result['hits']}/{result['total']})")
    if args.min_hit_rate is not None and result["top_k_hit_rate"] < args.min_hit_rate:
        print(f"Below threshold {args.min_hit_rate:.0%}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and the gate**

Run:

```powershell
& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest tests/test_ci_benchmark.py -q
& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' evaluation/ci_benchmark.py --min-hit-rate 0.8
```

Expected: tests PASS and the CLI prints a hit rate at or above 80%.

- [ ] **Step 5: Wire the gate into CI and document it**

Modify `.github/workflows/ci.yml` so the fast test step runs from the repository root and explicitly ignores local data directories:

```yaml
      - name: Fast unit tests
        run: pytest -q -m "not slow" --ignore=data --ignore=.pytest_cache

      - name: Retrieval smoke gate
        run: python evaluation/ci_benchmark.py --min-hit-rate 0.8
```

Add a README section under Testing:

```markdown
### 离线检索回归

CI 会运行固定语料的 AST/BM25 冒烟评测，不需要下载 embedding 模型：

```bash
python evaluation/ci_benchmark.py --min-hit-rate 0.8
```

低于门槛时命令返回非零码，适合作为合并前检查。
```

- [ ] **Step 6: Commit**

```bash
git add codebase-agent/evaluation/ci_benchmark.py codebase-agent/evaluation/data/ci_smoke.json codebase-agent/tests/test_ci_benchmark.py .github/workflows/ci.yml codebase-agent/README.md
git commit -m "test: add offline retrieval regression gate"
```
