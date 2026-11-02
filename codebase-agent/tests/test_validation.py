from pathlib import Path

import pytest

from web.validation import (
    validate_ref,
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


def test_parse_repo_url_rejects_query_and_fragment():
    with pytest.raises(RepoValidationError):
        parse_repo_url("https://github.com/psf/requests?tab=readme")
    with pytest.raises(RepoValidationError):
        parse_repo_url("https://github.com/psf/requests#readme")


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


def test_validate_ref_accepts_branch_names():
    assert validate_ref(None) is None
    assert validate_ref("main") == "main"
    assert validate_ref("release/1.0") == "release/1.0"


def test_validate_ref_rejects_option_injection():
    for ref in ("--upload-pack=calc", "-x", "a b", "a..b", "/main", "main/", "a//b"):
        with pytest.raises(RepoValidationError):
            validate_ref(ref)
