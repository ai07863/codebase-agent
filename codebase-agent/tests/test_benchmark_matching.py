from agent.react_loop import _cache_key
from config.settings import Settings
from evaluation.matching import path_matches


def test_exact_and_suffix_match():
    assert path_matches("fastapi/routing.py", "fastapi/routing.py")
    assert path_matches("routing.py", "fastapi/routing.py")


def test_substring_is_not_a_match():
    assert not path_matches("main.py", "domain.py")
    assert not path_matches("app.py", "myapp.py")


def test_directory_prefix_match():
    assert path_matches("render/", "render/json.go")
    assert path_matches("render/", "pkg/render/json.go")
    assert not path_matches("render/", "web/render.go")


def _settings(model="model-a"):
    return Settings(llm_model=model, embedding_model="emb-a")


def test_cache_key_changes_with_model():
    base = _cache_key("repo", "/nonexistent", "q", _settings(), None, None)
    other = _cache_key("repo", "/nonexistent", "q", _settings("model-b"), None, None)
    assert base != other


def test_cache_key_changes_with_history():
    no_hist = _cache_key("repo", "/nonexistent", "q", _settings(), None, None)
    with_hist = _cache_key(
        "repo", "/nonexistent", "q", _settings(),
        [{"role": "user", "content": "previous turn"}], None,
    )
    assert no_hist != with_hist