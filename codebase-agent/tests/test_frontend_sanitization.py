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


def test_no_raw_error_or_repo_name_innerhtml_interpolation():
    html = INDEX.read_text(encoding="utf-8")
    assert "❌ ${e.message}" not in html
    assert "innerHTML = '<div style=\"padding:12px;color:#e74c3c\">加载失败" not in html
    assert "${data.repo_name}" not in html
    assert "${r.name}" not in html
    assert "trace_id: traceId || null" in html
