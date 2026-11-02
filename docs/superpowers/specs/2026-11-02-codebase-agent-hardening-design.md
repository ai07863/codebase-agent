# CodeBase Agent Hardening - Design

## Goal

Harden the existing CodeBase Agent against path traversal, stored XSS in model output, and PR analysis mutating the shared clone, and add a fast retrieval regression gate that can run in CI without downloading an embedding model.

## Scope

In scope:

- Repository URL/name validation and containment under `REPOS_DIR` for every filesystem-facing repository operation.
- Local DOMPurify integration for Markdown answers and Mermaid SVG output, with a fail-closed fallback.
- PR analysis in a temporary git worktree so the shared clone's checked-out branch is not changed.
- A deterministic, model-free retrieval benchmark with a minimum hit-rate exit code, wired into CI.

Out of scope:

- Migrating repository directory names to `owner__repo` or `owner/repo`.
- Form-based login, session cookies, task queues, or multi-tenant storage.
- Expanding the real FastAPI/Gin benchmark datasets in this change.

## Known Limitation

Repository directory names remain the last URL segment (for example `fastapi`), preserving existing data and API paths. Two owners with the same repository name cannot be stored at the same time; instead of silently reusing the wrong clone, the web API returns `409` and the CLI exits with an error when the existing directory has a different `origin`.

## Components

### Repository validation (`web/validation.py`)

A small pure module with these responsibilities:

- `parse_repo_url(url: str) -> str`: accept `https`/`http` GitHub-style repository URLs, strip a trailing slash and `.git`, and return the final path segment as the repository name.
- `validate_repo_name(name: str) -> str`: accept only names matching `[A-Za-z0-9._-]+`, with at least one alphanumeric character, and reject `.`, `..`, absolute paths, separators, and control characters.
- `repo_path(repos_dir: str | Path, name: str) -> Path`: resolve the target and assert that it is a direct child of the resolved repositories directory.

All callers must use the validated name, not a raw path segment.

### Web API (`web/main.py`)

- Replace direct `Path(settings.repos_dir) / repo_name` construction with `repo_path(...)`.
- `POST /repos/analyze` parses and validates the URL before cloning and passes the validated URL to `git clone` as one argument.
- Path validation failures return `400`; missing repositories continue to return `404`.
- `DELETE /repos/{repo_name}` and file/graph/query endpoints use the same helper so they cannot escape `REPOS_DIR`.
- No change to the public URL shape.

### PR checkout (`analysis/pr_checkout.py`)

- `PRWorktree` context manager fetches `pull/<number>/head` into the shared clone, creates a detached worktree under a temporary directory, and yields its path.
- On exit, remove the worktree with `git worktree remove --force` and delete any remaining directory; failures are logged but never mask the original analysis exception.
- The shared clone's current branch and working tree are untouched.

`POST /analysis/pr` uses this context manager for parsing and impact analysis instead of checking out `FETCH_HEAD` in the shared clone.

### Frontend sanitization (`web/static/index.html`, vendored DOMPurify)

- Add `web/static/vendor/dompurify.min.js`, loaded before inline scripts.
- `sanitizeHtml` delegates to `DOMPurify.sanitize` with HTML and SVG profiles, and returns escaped text if DOMPurify is unavailable or throws.
- `renderAnswer` sanitizes the Marked output; Mermaid SVG insertion in `renderMermaidBlocks` and `openDiagram` also passes through `sanitizeHtml`.
- Mermaid initializes with `securityLevel: 'strict'`.
- No CDN dependency is introduced for DOMPurify.

### Fast retrieval regression (`evaluation/ci_benchmark.py`, `evaluation/data/ci_smoke.json`)

- The benchmark contains a small fixed set of code nodes and questions with expected file paths.
- It uses `ASTIndex` and `BM25Index` only, so it is deterministic, fast, and offline.
- CLI: `python evaluation/ci_benchmark.py --min-hit-rate 0.8`; exits non-zero below the threshold.
- CI runs this after fast unit tests.

## Data Flow

Analysis: request URL -> validated repository name -> contained path under `REPOS_DIR` -> `git clone` -> parse and index.

PR analysis: PR URL -> parsed owner/repo/number -> fetch PR head in shared clone -> detached worktree -> parse and report -> remove worktree.

Answer rendering: Markdown -> Marked -> DOMPurify -> DOM. Mermaid: source -> renderer -> DOMPurify -> DOM.

CI benchmark: fixed JSON -> AST/BM25 index -> top-k retrieval -> hit-rate threshold.

## Error Handling

- Invalid URL/name: HTTP 400 with a short message; never pass the raw value to a filesystem or git command.
- Missing repository: HTTP 404.
- PR fetch or clone failure: HTTP 502 where the failure is an upstream GitHub/git problem; 400 for an invalid PR URL.
- Worktree cleanup failure: log a warning; do not turn a successful analysis into a failure.
- DOMPurify unavailable: render escaped plain text, never raw HTML.
- Benchmark below threshold: non-zero exit for CI.

## Testing

- Unit tests for URL parsing, name validation, path containment (including `..`, absolute paths, backslashes, and a valid nested repository name).
- Web API tests for invalid repository names returning 400 without touching the filesystem.
- A temporary git repository test proving `PRWorktree` leaves the shared branch unchanged and removes the worktree.
- A static frontend test asserting local DOMPurify is loaded and sanitization is applied to Markdown and Mermaid SVG.
- Benchmark tests asserting the fixed corpus passes the configured gate and that an impossible threshold exits non-zero.

## Verification Commands

```powershell
& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' -m pytest -q -m "not slow" --ignore=data --ignore=.pytest_cache
& 'C:\Users\Tim\AppData\Local\Programs\Python\Python312\python.exe' evaluation/ci_benchmark.py --min-hit-rate 0.8
```
