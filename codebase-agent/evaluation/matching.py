"""Path matching helpers for retrieval benchmarks.

Exact matching (instead of substring) avoids false positives such as
``"main.py" in "domain.py"``.
"""


def norm_path(path: str) -> str:
    path = (path or "").replace("\\", "/").strip()
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def path_matches(expected: str, retrieved: str) -> bool:
    """Return True when a retrieved file matches the expected file/dir.

    - ``expected`` without a trailing slash must equal ``retrieved`` (or be a
      path suffix at a directory boundary).
    - ``expected`` ending in ``/`` matches any file under that directory.
    """
    exp = norm_path(expected)
    got = norm_path(retrieved)
    if not exp or not got:
        return False
    if exp.endswith("/"):
        return got.startswith(exp) or f"/{exp}" in f"/{got}"
    return got == exp or got.endswith("/" + exp)