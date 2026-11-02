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


def test_pr_worktree_uses_private_ref_and_cleans_it_up(tmp_path: Path):
    shared = _make_repo(tmp_path)
    ref = "refs/codebase-agent/pr-7"
    with PRWorktree(shared, 7):
        assert _git(shared, "rev-parse", "--verify", ref)
    missing = subprocess.run(
        ["git", "-C", str(shared), "rev-parse", "--verify", ref],
        capture_output=True,
        text=True,
    )
    assert missing.returncode != 0


def test_pr_worktree_reads_explicit_remote_ref_without_fetch_head(tmp_path: Path):
    shared = _make_repo(tmp_path)
    (shared / "app.py").write_text("def main():\n    return 2\n", encoding="utf-8")
    _git(shared, "commit", "-q", "-am", "local branch move")
    with PRWorktree(shared, 7) as worktree:
        assert "return 1" in (worktree / "app.py").read_text(encoding="utf-8")
