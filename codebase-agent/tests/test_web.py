from pathlib import Path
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
    monkeypatch.setattr(web_main.settings, "auth_user", "admin")
    monkeypatch.setattr(web_main.settings, "auth_password", "secret")
    token = base64.b64encode(b"admin:secret").decode("ascii")
    resp = client.get("/repos", headers={"Authorization": f"Basic {token}"})
    assert resp.status_code == 200


def test_analyze_rejects_invalid_branch(monkeypatch, tmp_path):
    monkeypatch.setattr(web_main.settings, "repos_dir", str(tmp_path))

    def _unexpected_run(*args, **kwargs):
        raise AssertionError("git must not run for an invalid branch")

    monkeypatch.setattr(web_main.subprocess, "run", _unexpected_run)
    resp = client.post(
        "/repos/analyze",
        json={"repo_url": "https://github.com/psf/requests", "branch": "--upload-pack=calc"},
    )
    assert resp.status_code == 400
