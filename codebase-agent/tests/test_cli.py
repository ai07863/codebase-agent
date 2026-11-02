from pathlib import Path
from types import SimpleNamespace

import cli.main as cli_main
from click.testing import CliRunner
from cli.main import cli


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "analyze" in result.output


def _settings(tmp_path):
    return SimpleNamespace(
        repos_dir=str(tmp_path / "repos"),
        repo_cache_dir=str(tmp_path / "cache"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        embedding_model="fake-model",
    )


def test_cli_rejects_existing_repo_with_different_origin(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    existing = Path(settings.repos_dir) / "demo"
    existing.mkdir(parents=True)
    monkeypatch.setattr(cli_main.Settings, "load", classmethod(lambda cls: settings))

    class _Result:
        returncode = 0
        stdout = "https://github.com/alice/demo.git\n"
        stderr = ""

    monkeypatch.setattr(cli_main.subprocess, "run", lambda *args, **kwargs: _Result())

    def _unexpected(*args, **kwargs):
        raise AssertionError("analysis must not start for a conflicting repository")

    monkeypatch.setattr(cli_main, "parse_repo_cached", _unexpected)
    result = CliRunner().invoke(cli, ["analyze", "https://github.com/bob/demo"])
    assert result.exit_code != 0
    assert "alice/demo" in result.output
    assert "bob/demo" in result.output


def test_cli_reuses_existing_repo_with_same_origin(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    existing = Path(settings.repos_dir) / "demo"
    existing.mkdir(parents=True)
    monkeypatch.setattr(cli_main.Settings, "load", classmethod(lambda cls: settings))

    class _Result:
        returncode = 0
        stdout = "https://github.com/alice/demo.git\n"
        stderr = ""

    monkeypatch.setattr(cli_main.subprocess, "run", lambda *args, **kwargs: _Result())
    calls = {"parsed": 0}

    def _parse(*args, **kwargs):
        calls["parsed"] += 1
        return []

    class _Embedder:
        model_name = "fake"

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts):
            return [[0.0] for _ in texts]

    class _Store:
        def __init__(self, *args, **kwargs):
            pass

        def add(self, *args, **kwargs):
            pass

    monkeypatch.setattr(cli_main, "parse_repo_cached", _parse)
    monkeypatch.setattr(cli_main, "Embedder", _Embedder)
    monkeypatch.setattr(cli_main, "VectorStore", _Store)
    monkeypatch.setattr(cli_main.console, "input", lambda *args, **kwargs: (_ for _ in ()).throw(EOFError()))
    result = CliRunner().invoke(cli, ["analyze", "https://github.com/alice/demo"])
    assert result.exit_code == 0
    assert calls["parsed"] == 1
