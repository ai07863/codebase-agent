import logging
import re
import shutil
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Iterator


logger = logging.getLogger("codebase-agent.pr")
_LOCKS_GUARD = Lock()
_PR_LOCKS: dict[tuple[str, int], Lock] = {}
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _get_pr_lock(repo: Path, pr_number: int) -> Lock:
    key = (str(repo), pr_number)
    with _LOCKS_GUARD:
        lock = _PR_LOCKS.get(key)
        if lock is None:
            lock = Lock()
            _PR_LOCKS[key] = lock
        return lock


class PRWorktreeError(RuntimeError):
    pass


@contextmanager
def PRWorktree(repo_path: str | Path, pr_number: int) -> Iterator[Path]:
    repo = Path(repo_path).resolve()
    lock = _get_pr_lock(repo, pr_number)
    with lock:
        worktree_parent = Path(tempfile.mkdtemp(prefix="codebase-agent-pr-"))
        worktree = worktree_parent / f"pr-{pr_number}"
        ref = f"refs/codebase-agent/pr-{pr_number}"
        created = False
        try:
            fetch = subprocess.run(
                ["git", "-C", str(repo), "fetch", "--depth", "1", "origin",
                 f"+refs/pull/{pr_number}/head:{ref}"],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if fetch.returncode != 0:
                raise PRWorktreeError(fetch.stderr.strip() or "Failed to fetch PR head")
            add = subprocess.run(
                ["git", "-C", str(repo), "worktree", "add", "--detach", str(worktree), ref],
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
            delete_ref = subprocess.run(
                ["git", "-C", str(repo), "update-ref", "-d", ref],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if delete_ref.returncode != 0:
                logger.warning("private PR ref cleanup failed: %s", delete_ref.stderr)
            shutil.rmtree(worktree_parent, ignore_errors=True)


@contextmanager
def CommitWorktree(repo_path: str | Path, commit_sha: str, label: str = "base") -> Iterator[Path]:
    """Fetch a specific commit SHA and check it out in an isolated temporary worktree."""
    sha = (commit_sha or "").strip()
    if not _SHA_RE.fullmatch(sha):
        raise PRWorktreeError(f"Invalid commit SHA: {commit_sha!r}")

    repo = Path(repo_path).resolve()
    worktree_parent = Path(tempfile.mkdtemp(prefix=f"codebase-agent-{label}-"))
    worktree = worktree_parent / f"{label}-{sha[:12]}"
    ref = f"refs/codebase-agent/{label}-{sha[:12]}-{uuid.uuid4().hex[:8]}"
    created = False
    try:
        # Check whether the commit object is already available locally before fetching.
        verify = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True, text=True, timeout=15,
        )
        target_rev = sha
        if verify.returncode != 0:
            fetch = subprocess.run(
                ["git", "-C", str(repo), "fetch", "--depth", "1", "origin", f"+{sha}:{ref}"],
                capture_output=True, text=True, timeout=180,
            )
            if fetch.returncode != 0:
                raise PRWorktreeError(fetch.stderr.strip() or f"Failed to fetch commit {sha}")
            target_rev = ref

        add = subprocess.run(
            ["git", "-C", str(repo), "worktree", "add", "--detach", str(worktree), target_rev],
            capture_output=True, text=True, timeout=60,
        )
        if add.returncode != 0:
            raise PRWorktreeError(add.stderr.strip() or f"Failed to create worktree for {sha}")
        created = True
        yield worktree
    finally:
        if created:
            remove = subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(worktree)],
                capture_output=True, text=True, timeout=60,
            )
            if remove.returncode != 0:
                logger.warning("commit worktree remove failed: %s", remove.stderr)
        if verify_ref_exists := subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", ref],
            capture_output=True, text=True, timeout=15,
        ):
            if verify_ref_exists.returncode == 0:
                subprocess.run(
                    ["git", "-C", str(repo), "update-ref", "-d", ref],
                    capture_output=True, text=True, timeout=30,
                )
        shutil.rmtree(worktree_parent, ignore_errors=True)
