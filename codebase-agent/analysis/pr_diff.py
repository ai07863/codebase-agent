import ssl
import re
import subprocess
from pathlib import Path
import httpx
from dataclasses import dataclass, field


def _ssl_verify():
    """Use the OS trust store (via truststore) when available.

    Corporate/accelerator proxies (e.g. Steam++/Watt Toolkit) install their own
    root CA into the Windows store; Python's bundled certifi bundle does not know
    it, so plain httpx fails TLS verification. truststore makes httpx trust the
    same store git/.NET use."""
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return True


@dataclass
class ChangedFile:
    path: str
    additions: int
    deletions: int
    patch: str
    status: str  # added, modified, deleted, renamed
    previous_path: str | None = None


@dataclass
class PRInfo:
    owner: str
    repo: str
    number: int
    title: str
    description: str
    base_branch: str
    head_branch: str
    base_sha: str = ""
    head_sha: str = ""


@dataclass
class PRDiff:
    pr: PRInfo
    files: list[ChangedFile] = field(default_factory=list)


def parse_github_url(url: str) -> PRInfo | None:
    pattern = r"github\.com/([^/]+)/([^/]+)/pull/(\d+)"
    m = re.search(pattern, url)
    if not m:
        return None
    return PRInfo(owner=m.group(1), repo=m.group(2), number=int(m.group(3)),
                  title="", description="", base_branch="", head_branch="")


def fetch_pr_diff(url: str, token: str | None = None) -> PRDiff:
    pr_info = parse_github_url(url)
    if not pr_info:
        raise ValueError(f"Invalid GitHub PR URL: {url}")

    headers = {"Accept": "application/vnd.github.v3.diff"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    diff_url = f"https://api.github.com/repos/{pr_info.owner}/{pr_info.repo}/pulls/{pr_info.number}"
    headers_meta = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers_meta["Authorization"] = f"Bearer {token}"

    with httpx.Client(verify=_ssl_verify()) as client:
        meta_resp = client.get(diff_url, headers=headers_meta)
        meta_resp.raise_for_status()
        meta = meta_resp.json()
        pr_info.title = meta.get("title", "")
        pr_info.description = meta.get("body", "")
        pr_info.base_branch = meta.get("base", {}).get("ref", "")
        pr_info.head_branch = meta.get("head", {}).get("ref", "")
        pr_info.base_sha = meta.get("base", {}).get("sha", "")
        pr_info.head_sha = meta.get("head", {}).get("sha", "")

        # Fetch diff pinned to base_sha...head_sha when both SHAs are known so concurrent PR pushes cannot drift.
        raw_diff = None
        if pr_info.base_sha and pr_info.head_sha:
            compare_url = (
                f"https://api.github.com/repos/{pr_info.owner}/{pr_info.repo}"
                f"/compare/{pr_info.base_sha}...{pr_info.head_sha}"
            )
            try:
                cmp_resp = client.get(compare_url, headers=headers)
                if cmp_resp.status_code == 200:
                    raw_diff = cmp_resp.text
            except httpx.HTTPError:
                raw_diff = None

        if raw_diff is None:
            diff_resp = client.get(diff_url, headers=headers)
            diff_resp.raise_for_status()
            raw_diff = diff_resp.text

    files = _parse_diff(raw_diff)
    return PRDiff(pr=pr_info, files=files)


def diff_between_commits(repo_path: str | Path, base_sha: str, head_sha: str) -> list[ChangedFile] | None:
    """Generate diff directly from two verified local Git commits so diff and AST share the exact snapshot."""
    if not base_sha or not head_sha:
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "-c", "core.quotepath=false", "diff", "-M", base_sha, head_sha],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
    except Exception:
        return None
    if res.returncode != 0:
        return None
    return _parse_diff(res.stdout)


_C_ESCAPES = {
    "a": b"\a", "b": b"\b", "f": b"\f", "n": b"\n",
    "r": b"\r", "t": b"\t", "v": b"\v", "\\": b"\\", '"': b'"',
}


def _decode_git_path(raw: str) -> str:
    """Decode a Git C-quoted path (including UTF-8 octal escapes like \\344\\270\\255)."""
    s = (raw or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        buf = bytearray()
        i = 0
        n = len(inner)
        while i < n:
            ch = inner[i]
            if ch == "\\" and i + 1 < n:
                nxt = inner[i + 1]
                if "0" <= nxt <= "7":
                    j = i + 1
                    while j < n and j < i + 4 and "0" <= inner[j] <= "7":
                        j += 1
                    buf.append(int(inner[i + 1 : j], 8) & 0xFF)
                    i = j
                    continue
                if nxt in _C_ESCAPES:
                    buf.extend(_C_ESCAPES[nxt])
                    i += 2
                    continue
            buf.extend(ch.encode("utf-8"))
            i += 1
        return buf.decode("utf-8", errors="replace")
    return s


def _strip_single_prefix(path: str, prefix: str) -> str:
    return path[len(prefix):] if path.startswith(prefix) else path


def _read_git_token(s: str, pos: int) -> tuple[str, int]:
    """Read one Git diff path token (quoted or unquoted) starting at pos."""
    n = len(s)
    while pos < n and s[pos] == " ":
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] == '"':
        i = pos + 1
        while i < n:
            if s[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if s[i] == '"':
                return s[pos : i + 1], i + 1
            i += 1
        return s[pos:], n
    i = pos
    while i < n and s[i] != " ":
        i += 1
    return s[pos:i], i


def _parse_diff_git_header(line: str) -> tuple[str, str]:
    rest = line[len("diff --git "):].strip()
    if not rest:
        return "", ""
    if rest.startswith('"'):
        t1, pos = _read_git_token(rest, 0)
        t2, _ = _read_git_token(rest, pos)
        old_p = _strip_single_prefix(_decode_git_path(t1), "a/")
        new_p = _strip_single_prefix(_decode_git_path(t2), "b/")
        return old_p, new_p
    # Split on " b/" or ' "b/' to support spaces in unquoted paths as well.
    m = re.match(r'^a/(.+?)\s+("b/.*|b/.*)$', rest)
    if m:
        old_p = _decode_git_path(m.group(1))
        new_p = _strip_single_prefix(_decode_git_path(m.group(2)), "b/")
        return old_p, new_p
    t1, pos = _read_git_token(rest, 0)
    t2, _ = _read_git_token(rest, pos)
    return (
        _strip_single_prefix(_decode_git_path(t1), "a/"),
        _strip_single_prefix(_decode_git_path(t2), "b/"),
    )


def _parse_diff(raw_diff: str) -> list[ChangedFile]:
    files: list[ChangedFile] = []
    current: ChangedFile | None = None

    for line in raw_diff.split("\n"):
        if line.startswith("diff --git "):
            if current is not None:
                files.append(current)
            old_p, new_p = _parse_diff_git_header(line)
            prev = old_p if (old_p and new_p and old_p != new_p) else None
            current = ChangedFile(
                path=new_p or old_p,
                additions=0,
                deletions=0,
                patch="",
                status="modified",
                previous_path=prev,
            )
            continue
        if current is None:
            continue

        if line.startswith("new file mode"):
            current.status = "added"
        elif line.startswith("deleted file mode"):
            current.status = "deleted"
        elif line.startswith("rename from "):
            current.status = "renamed"
            # rename from/to carry raw repository-relative paths WITHOUT a/ or b/ prefixes.
            current.previous_path = _decode_git_path(line[len("rename from "):])
        elif line.startswith("rename to "):
            current.status = "renamed"
            current.path = _decode_git_path(line[len("rename to "):])
        elif line.startswith("--- "):
            src_raw = line[4:].split("\t", 1)[0].strip()
            if src_raw == "/dev/null":
                current.status = "added"
            else:
                decoded = _strip_single_prefix(_decode_git_path(src_raw), "a/")
                if current.status == "deleted" and decoded:
                    current.path = decoded
                elif decoded and decoded != current.path and not current.previous_path:
                    current.previous_path = decoded
        elif line.startswith("+++ "):
            target_raw = line[4:].split("\t", 1)[0].strip()
            if target_raw == "/dev/null":
                current.status = "deleted"
            else:
                current.path = _strip_single_prefix(_decode_git_path(target_raw), "b/")
        elif line.startswith("@@") or line.startswith(" ") or line.startswith("\\ No newline"):
            current.patch += line + "\n"
        elif line.startswith("+"):
            current.additions += 1
            current.patch += line + "\n"
        elif line.startswith("-"):
            current.deletions += 1
            current.patch += line + "\n"

    if current is not None:
        files.append(current)
    return files