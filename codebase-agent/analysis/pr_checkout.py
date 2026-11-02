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
