import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse


class RepoValidationError(ValueError):
    pass


_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_REF_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


def parse_repo_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RepoValidationError("Only http(s) repository URLs are supported")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise RepoValidationError("Repository URL must not include credentials, query, or fragment")
    segments = [segment for segment in parsed.path.split("/") if segment]
    if len(segments) != 2:
        raise RepoValidationError("URL must be in the form https://host/owner/repository")
    name = segments[-1]
    if name.endswith(".git"):
        name = name[:-4]
    return validate_repo_name(name)


def validate_repo_name(name: str) -> str:
    if not isinstance(name, str):
        raise RepoValidationError("Repository name must be a string")
    candidate = name.strip()
    if not candidate or candidate in (".", ".."):
        raise RepoValidationError("Invalid repository name")
    if candidate != name or not _NAME_RE.fullmatch(candidate):
        raise RepoValidationError("Repository name contains unsupported characters")
    if not any(char.isalnum() for char in candidate):
        raise RepoValidationError("Repository name must contain a letter or digit")
    return candidate


def repo_path(repos_dir: str | Path, name: str) -> Path:
    root = Path(repos_dir).resolve()
    target = (root / validate_repo_name(name)).resolve()
    if target.parent != root:
        raise RepoValidationError("Repository path escapes the repositories directory")
    return target


def validate_ref(ref: str | None) -> str | None:
    if ref is None:
        return None
    if not isinstance(ref, str):
        raise RepoValidationError("Branch must be a string")
    if not ref or ref.strip() != ref:
        raise RepoValidationError("Invalid branch name")
    if ref.startswith("-") or ref.startswith("/") or ref.endswith("/"):
        raise RepoValidationError("Invalid branch name")
    if not _REF_RE.fullmatch(ref) or ".." in ref or "//" in ref:
        raise RepoValidationError("Branch name contains unsupported characters")
    return ref


def _normalize_origin(url: str | None) -> tuple[str, str] | None:
    raw = (url or "").strip()
    if not raw:
        return None
    if raw.startswith("git@") and ":" in raw:
        host, path = raw[4:].split(":", 1)
        raw = f"https://{host}/{path}"
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    path = parsed.path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    if not host or not path:
        return None
    return host, path.rstrip("/").lower()


def origin_matches(existing: str | None, requested: str | None) -> bool:
    left = _normalize_origin(existing)
    right = _normalize_origin(requested)
    return left is not None and left == right


def read_origin(repo_dir: str | Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), "config", "--get", "remote.origin.url"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None
