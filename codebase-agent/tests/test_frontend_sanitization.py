from pathlib import Path


STATIC = Path(__file__).resolve().parents[1] / "web" / "static"
INDEX = STATIC / "index.html"
APP_JS = STATIC / "app.js"
APP_CSS = STATIC / "app.css"
DOMPURIFY = STATIC / "vendor" / "dompurify.min.js"


def test_static_assets_and_dompurify_exist():
    assert INDEX.is_file()
    assert APP_JS.is_file()
    assert APP_CSS.is_file()
    assert DOMPURIFY.is_file()
    assert DOMPURIFY.stat().st_size > 1000


def test_index_loads_local_dompurify_before_app_script():
    html = INDEX.read_text(encoding="utf-8")
    assert "/ui/vendor/dompurify.min.js" in html
    assert "/ui/app.js" in html
    assert "/ui/app.css" in html
    assert html.index("dompurify.min.js") < html.index("/ui/app.js")


def test_render_answer_uses_dompurify():
    js = APP_JS.read_text(encoding="utf-8")
    assert "DOMPurify.sanitize" in js
    assert "USE_PROFILES" in js


def test_mermaid_svg_is_sanitized():
    js = APP_JS.read_text(encoding="utf-8")
    assert "sanitizeHtml(svg)" in js
    assert "securityLevel: 'strict'" in js


def test_no_raw_error_or_repo_name_innerhtml_interpolation():
    js = APP_JS.read_text(encoding="utf-8")
    inner_lines = [line for line in js.splitlines() if "innerHTML" in line]
    for line in inner_lines:
        assert "${e.message}" not in line
        assert "${data.repo_name}" not in line
        assert "${r.name}" not in line
    assert "trace_id: traceId || null" in js


def test_ui_supports_themes_abort_and_pr_dashboard():
    css = APP_CSS.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")
    for theme in ('[data-theme="dark"]', '[data-theme="light"]', '[data-theme="dopamine"]'):
        assert theme in css
    assert "AbortController" in js
    assert "/refresh" in js
    assert "pr-dashboard" in js
