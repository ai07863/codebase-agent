import hashlib
import json
import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
from openai import (
    OpenAI, APIConnectionError, APITimeoutError, AuthenticationError,
    PermissionDeniedError, NotFoundError, BadRequestError,
)
from config.settings import Settings
from retrieval.vector_store import VectorStore, SearchResult
from retrieval.ast_index import ASTIndex
from retrieval.hybrid_search import hybrid_search, diversify
from embedding.embedder import Embedder
from agent.router import classify_query, is_overview_query
from agent.tools.file_reader import read_file_tool
from code_parser.relationship import build_project_map, find_callers
from code_parser.repo_cache import load_repo_scope, source_fingerprint
from cache.redis_cache import Cache, get_shared_cache, is_cache_circuit_open, mark_cache_failed
from web.files import resolve_repo_file


logger = logging.getLogger("codebase-agent.retrieval")


_SYSTEM_PROMPT = """You are a codebase analysis assistant. You answer questions about a code repository.

You are given:
1. A project structure map (files and how many functions/classes each contains).
2. Relevant source excerpts (with 1-hop call relationships when available).

Rules:
1. Base your answer on the provided material. Do not invent files, modules, or APIs that are not shown.
2. Cite sources compactly: name the file like `path/to/file.py`. Add `:line` only when pointing at one specific definition, and never cite a line range.
3. Do not repeat the same citation in every sentence.
4. Answer as much as the material allows. If part of the question is not covered, use tools if available or briefly say which part is missing instead of padding the answer with caveats."""


_STOP_WORDS = {
    "where", "is", "are", "the", "a", "an", "defined", "function", "class",
    "method", "definition", "location", "of", "how", "does", "do", "work",
    "works", "what", "which", "in", "to", "for", "find", "show", "me", "this",
    "that", "and", "or", "used", "use",
}

_FOLLOWUP_HINTS = (
    "它", "这个", "那个", "上面", "刚才", "这里", "里面", "其中", "继续", "详细",
    "it", "this", "that", "they", "them", "above", "same", "more detail",
)

_LANG_BY_EXT = {
    ".py": "python",
    ".go": "go",
    ".js": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".rs": "rust",
    ".rb": "ruby",
    ".sh": "bash",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".sql": "sql",
}

_MAX_SNIPPET_LINES = 80
_MAX_CONTEXT_CHARS = 24_000
_MAX_HISTORY_CHARS = 8_000
_MAX_TOOL_ROUNDS = 3
_MAX_TOOLS_PER_ROUND = 4
_DSML_LEAK_RE = re.compile(r"<\s*[｜|]\s*DSML\s*[｜|]", re.IGNORECASE)

# Cache key versioning: bump _CACHE_SCHEMA on layout changes and _PROMPT_VERSION
# whenever _SYSTEM_PROMPT (or the message layout) changes, so old answers are not reused.
_CACHE_SCHEMA = "v5"
_PROMPT_VERSION = "p2"


def _fence_lang(file_path: str) -> str:
    return _LANG_BY_EXT.get(Path(file_path).suffix.lower(), "")


def _identifiers(query: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query)
    return [t for t in tokens if t.lower() not in _STOP_WORDS]


def _extract_identifier(query: str) -> str:
    candidates = _identifiers(query)
    return candidates[0] if candidates else query


def _choose_identifier(query: str, ast_index: ASTIndex) -> str:
    """Pick the query token that actually exists in the index (not just the first)."""
    candidates = _identifiers(query)
    for candidate in candidates:
        if ast_index.lookup(candidate):
            return candidate
    return candidates[0] if candidates else query


def _expand_followup_query(query: str, history: list[dict] | None) -> str:
    """Enrich pronoun-heavy follow-up queries with symbols from the previous turn for retrieval."""
    if not history:
        return query
    q_lower = query.lower()
    has_pronoun = any(h in q_lower for h in _FOLLOWUP_HINTS)
    has_own_ident = bool(_identifiers(query))
    if not has_pronoun and has_own_ident:
        return query
    recent_text = " ".join(
        (m.get("content") or "")[:400] for m in history[-2:] if m.get("role") in ("user", "assistant")
    )
    hints = []
    for tok in _identifiers(recent_text):
        if len(tok) >= 3 and tok not in hints:
            hints.append(tok)
        if len(hints) >= 5:
            break
    if not hints:
        return query
    return f"{query} {' '.join(hints)}"


_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _read_git_file_lines(repo_path: str, file_path: str, commit_sha: str | None) -> list[str] | None:
    sha = (commit_sha or "").strip()
    if not sha or not _GIT_SHA_RE.fullmatch(sha):
        return None
    rel = (file_path or "").replace("\\", "/").strip()
    if not rel or rel.startswith("/") or ".." in Path(rel).parts or ":" in rel:
        return None
    rel = rel.lstrip("./")
    try:
        res = subprocess.run(
            ["git", "-C", repo_path, "show", f"{sha}:{rel}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.splitlines()
    except Exception:
        pass
    return None


def _read_snippet(repo_path: str, file_path: str, start_line: int, end_line: int,
                  max_lines: int = _MAX_SNIPPET_LINES,
                  commit_sha: str | None = None,
                  node_body: str | None = None) -> str:
    start = max(1, int(start_line or 1))
    end = min(max(start, int(end_line or start)), start + max_lines - 1)
    git_lines = _read_git_file_lines(repo_path, file_path, commit_sha)
    if git_lines is not None:
        return "\n".join(git_lines[start - 1 : end])
    if node_body:
        return "\n".join(node_body.splitlines()[:max_lines])
    full = Path(repo_path) / file_path
    if not full.exists():
        return ""
    return read_file_tool(str(full), start, end)


def _retrieve(query: str, vector_store: VectorStore, ast_index: ASTIndex,
              embedder: Embedder, route: str, k: int = 5,
              overview: bool = False) -> list[SearchResult]:
    if route == "exact":
        results = ast_index.search_by_name(_choose_identifier(query, ast_index))
        if results and float(getattr(results[0], "score", 0.0)) >= 2.0:
            return results[:k]
    if overview:
        return diversify(hybrid_search(query, vector_store, ast_index, embedder, k * 3), k)
    return hybrid_search(query, vector_store, ast_index, embedder, k)


def _relation_hint(result: SearchResult, ast_index: ASTIndex | None) -> str:
    if ast_index is None:
        return ""
    node = next((n for n in ast_index.lookup(result.name) if n.node_id == result.node_id), None)
    if node is None or node.type in ("doc", "module"):
        return ""
    parts = []
    defined = set(ast_index.by_name.keys())
    callees = [c for c in node.calls if c in defined and c != node.name][:6]
    if callees:
        parts.append(f"Calls: {', '.join(callees)}")
    caller_nodes = ast_index.call_index.find_callers(node)
    callers = [c.name for c in caller_nodes if c.name != node.name][:6]
    if callers:
        parts.append(f"Called by: {', '.join(dict.fromkeys(callers))}")
    return f"_{' | '.join(parts)}_\n" if parts else ""


def _build_context(results: list[SearchResult], repo_path: str, project_map: str = "",
                   ast_index: ASTIndex | None = None,
                   max_chars: int = _MAX_CONTEXT_CHARS,
                   commit_sha: str | None = None) -> str:
    sections = []
    budget = max_chars
    if project_map:
        sec = f"## Project structure\n{project_map}"
        sections.append(sec)
        budget -= len(sec)
    node_by_id = {n.node_id: n for n in ast_index.nodes} if ast_index is not None else {}
    blocks = []
    for r in results:
        if budget <= 200:
            break
        snap_node = node_by_id.get(r.node_id)
        code = _read_snippet(
            repo_path, r.file_path, r.start_line, r.end_line,
            commit_sha=commit_sha,
            node_body=(snap_node.body if snap_node and snap_node.body else None),
        )
        if not code:
            continue
        lang = _fence_lang(r.file_path)
        rel_line = _relation_hint(r, ast_index)
        header = f"### {r.file_path} — {r.name}\n{rel_line}```{lang}\n"
        footer = "\n```"
        allowed_code = budget - len(header) - len(footer)
        if allowed_code < 120:
            break
        if len(code) > allowed_code:
            code = code[:allowed_code].rstrip() + "\n# ... (truncated)"
        block = f"{header}{code}{footer}"
        blocks.append(block)
        budget -= len(block) + 2
    source = "\n\n".join(blocks) if blocks else "(no source code retrieved)"
    sections.append(f"## Relevant source\n{source}")
    return "\n\n".join(sections)


_DIAGRAM_INSTRUCTION = (
    "This is a structure/architecture question. Also include a Mermaid flowchart "
    "(a fenced ```mermaid block starting with `graph TD`) that summarizes the main "
    "modules/files and how they relate, based on the project structure above."
)


def _build_user_message(query: str, context: str, overview: bool = False) -> str:
    parts = [
        f"Question: {query}",
        f"Material retrieved from the repository:\n\n{context}",
    ]
    if overview:
        parts.append(_DIAGRAM_INSTRUCTION)
    parts.append(
        "Answer the question based on the material above. "
        "Cite files compactly (line numbers only for specific definitions)."
    )
    return "\n\n".join(parts)


def _trim_history(history: list[dict] | None, max_chars: int = _MAX_HISTORY_CHARS) -> list[dict]:
    valid = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in (history or [])[-12:]
        if msg.get("role") in ("user", "assistant") and msg.get("content")
    ]
    kept: list[dict] = []
    total = 0
    for msg in reversed(valid):
        size = len(msg["content"])
        if kept and total + size > max_chars:
            break
        kept.append(msg)
        total += size
    kept.reverse()
    return kept


def _build_messages(query: str, context: str, overview: bool = False,
                    history: list[dict] | None = None,
                    recall: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    if recall:
        lines = "\n".join(
            f"[{m.get('role', 'user')}] {(m.get('text') or '')[:800]}" for m in recall
        )
        messages.append({
            "role": "system",
            "content": "这是可能与当前问题相关的**更早对话**片段，可用于回溯：\n" + lines,
        })
    messages.extend(_trim_history(history))
    messages.append({"role": "user", "content": _build_user_message(query, context, overview)})
    return messages


_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search the repository for functions, classes, or keywords when the initial excerpts are insufficient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Symbol name or search phrase"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of a file inside the repository by relative path and line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path inside the repository"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 120},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_callers",
            "description": "Find functions/methods in the repository that call a given symbol name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Function or method name"},
                },
                "required": ["symbol"],
            },
        },
    },
]


def _merge_citations(initial: list[dict], tool_cites: list[dict], limit: int = 10) -> list[dict]:
    """Combine tool-verified citations (prioritized) with initial retrieval citations without duplicates."""
    merged: list[dict] = []
    seen: set[tuple[str, int, int]] = set()
    for c in list(tool_cites) + list(initial):
        key = (str(c.get("file_path") or ""), int(c.get("start_line") or 0), int(c.get("end_line") or 0))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        merged.append(c)
        if len(merged) >= limit:
            break
    return merged


def _execute_tool(name: str, raw_args: str, repo_path: str,
                  vector_store: VectorStore, ast_index: ASTIndex, embedder: Embedder,
                  commit_sha: str | None = None,
                  tool_citations: list[dict] | None = None) -> str:
    try:
        args = json.loads(raw_args or "{}")
    except ValueError:
        return "Invalid JSON arguments."

    if name == "search_code":
        q = str(args.get("query") or "").strip()
        if not q:
            return "Empty query."
        hits = hybrid_search(q, vector_store, ast_index, embedder, k=5)
        if not hits:
            return "No matches found."
        node_by_id = {n.node_id: n for n in ast_index.nodes}
        lines = []
        for idx_h, h in enumerate(hits):
            snap_node = node_by_id.get(h.node_id)
            snippet = _read_snippet(
                repo_path, h.file_path, h.start_line, h.end_line, max_lines=30,
                commit_sha=commit_sha,
                node_body=(snap_node.body if snap_node and snap_node.body else None),
            )
            lines.append(f"### {h.file_path}:{h.start_line} — {h.name}\n{snippet[:1000]}")
            if tool_citations is not None and idx_h < 3 and snippet.strip():
                tool_citations.append({
                    "name": h.name,
                    "file_path": h.file_path,
                    "start_line": h.start_line,
                    "end_line": h.end_line,
                    "score": round(float(h.score), 4),
                    "commit_sha": commit_sha or "",
                    "snippet": snippet[:400],
                    "source": "tool:search_code",
                })
        return "\n\n".join(lines)[:4000]

    if name == "read_file":
        rel = str(args.get("file_path") or "").strip()
        start = max(1, int(args.get("start_line") or 1))
        end = max(start, min(start + 119, int(args.get("end_line") or (start + 99))))
        norm_rel = rel.replace("\\", "/").lstrip("./")
        git_lines = _read_git_file_lines(repo_path, rel, commit_sha)
        if git_lines is not None:
            total = len(git_lines)
            eff_start = min(start, max(1, total))
            eff_end = min(end, total)
            content = "\n".join(git_lines[eff_start - 1 : eff_end])[:4000]
            if tool_citations is not None and content.strip() and total >= eff_start >= 1:
                tool_citations.append({
                    "name": Path(norm_rel).name,
                    "file_path": norm_rel,
                    "start_line": eff_start,
                    "end_line": max(eff_start, eff_end),
                    "score": 1.0,
                    "commit_sha": commit_sha or "",
                    "snippet": content[:400],
                    "source": "tool:read_file",
                })
            return content
        try:
            target = resolve_repo_file(Path(repo_path), rel)
        except Exception as exc:
            return f"Cannot read file: {exc}"
        content = read_file_tool(str(target), start, end)[:4000]
        if tool_citations is not None and content.strip():
            try:
                total = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError:
                total = end
            eff_start = min(start, max(1, total))
            eff_end = min(end, max(eff_start, total))
            tool_citations.append({
                "name": Path(norm_rel).name,
                "file_path": norm_rel,
                "start_line": eff_start,
                "end_line": eff_end,
                "score": 1.0,
                "commit_sha": commit_sha or "",
                "snippet": content[:400],
                "source": "tool:read_file",
            })
        return content

    if name == "find_callers":
        symbol = str(args.get("symbol") or "").strip()
        if not symbol:
            return "Empty symbol."
        caller_nodes = ast_index.call_index.find_callers_by_name(symbol)
        callers = list(dict.fromkeys(f"{c.name} ({c.file_path})" for c in caller_nodes))[:20]
        if not callers:
            return f"No callers found for `{symbol}`."
        return f"Callers of `{symbol}`: {', '.join(callers)}"

    return f"Unknown tool: {name}"


_NON_RETRYABLE = (AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError)


def _chat(client: OpenAI, model: str, messages: list[dict],
          timeout: float = 60, retries: int = 2, tools: list[dict] | None = None):
    last = None
    for attempt in range(retries + 1):
        try:
            kwargs = {"model": model, "messages": messages, "temperature": 0.3, "timeout": timeout}
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            return client.chat.completions.create(**kwargs)
        except BadRequestError:
            if tools:
                # Some OpenAI-compatible models do not support tool calling; retry once without tools.
                tools = None
                continue
            raise
        except _NON_RETRYABLE:
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status in (400, 401, 403, 404):
                if status == 400 and tools:
                    tools = None
                    continue
                raise
            last = exc
            if attempt < retries:
                delay = min(8.0, 0.5 * (2 ** attempt))
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s; retry in %.1fs",
                    attempt + 1, retries + 1, exc, delay,
                )
                time.sleep(delay)
    raise last


def _has_raw_tool_markup(text: str) -> bool:
    return bool(text and _DSML_LEAK_RE.search(text))


def _strip_raw_tool_markup(text: str) -> str:
    if not text:
        return ""
    m = _DSML_LEAK_RE.search(text)
    return text[: m.start()].strip() if m else text


def _build_synthesis_messages(base_messages: list[dict], tool_notes: list[tuple[str, str]]) -> list[dict]:
    """Flatten gathered tool outputs into a plain user prompt so final synthesis never triggers DSML/empty tool loops."""
    if not tool_notes:
        return list(base_messages)
    sections = []
    budget = 14_000
    for desc, output in tool_notes:
        snippet = (output or "").strip()[:3000]
        block = f"### Tool result: {desc}\n{snippet}"
        if budget - len(block) < 200 and sections:
            break
        sections.append(block)
        budget -= len(block) + 2
    synth = list(base_messages)
    synth.append({
        "role": "user",
        "content": (
            "Additional code evidence gathered via tools:\n\n"
            + "\n\n".join(sections)
            + "\n\nYou now have enough context. Do NOT invoke any tools or emit XML/DSML tool markup. "
              "Write the complete, accurate final answer directly."
        ),
    })
    return synth


def _run_react_chat(client: OpenAI, model: str, messages: list[dict],
                    repo_path: str, vector_store: VectorStore, ast_index: ASTIndex,
                    embedder: Embedder, timeout: float = 60, retries: int = 2,
                    enable_tools: bool = True,
                    meta: dict | None = None,
                    commit_sha: str | None = None) -> tuple[str, int, int, int]:
    """Run up to _MAX_TOOL_ROUNDS of tool-assisted chat; returns (answer, prompt_tok, comp_tok, tool_calls)."""
    working = list(messages)
    tool_notes: list[tuple[str, str]] = []
    tool_citations: list[dict] = []
    total_prompt = 0
    total_comp = 0
    tool_count = 0
    tools = _AGENT_TOOLS if enable_tools else None

    for round_idx in range(_MAX_TOOL_ROUNDS):
        use_tools = tools if round_idx < _MAX_TOOL_ROUNDS - 1 else None
        req_messages = (
            _build_synthesis_messages(messages, tool_notes)
            if (use_tools is None and tool_notes)
            else working
        )
        response = _chat(client, model, req_messages, timeout=timeout, retries=retries, tools=use_tools)
        usage = getattr(response, "usage", None)
        if usage is not None:
            total_prompt += int(getattr(usage, "prompt_tokens", 0) or 0)
            total_comp += int(getattr(usage, "completion_tokens", 0) or 0)

        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        if meta is not None:
            meta["finish_reason"] = finish_reason
        msg = choice.message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls or not use_tools:
            content = (msg.content or "").strip()
            # Fallback synthesis if model returned empty text or leaked raw DSML tags after tool rounds.
            if (not content or _has_raw_tool_markup(content)) and tool_notes and req_messages is working:
                synth_resp = _chat(
                    client, model, _build_synthesis_messages(messages, tool_notes),
                    timeout=timeout, retries=retries, tools=None,
                )
                s_usage = getattr(synth_resp, "usage", None)
                if s_usage is not None:
                    total_prompt += int(getattr(s_usage, "prompt_tokens", 0) or 0)
                    total_comp += int(getattr(s_usage, "completion_tokens", 0) or 0)
                s_choice = synth_resp.choices[0]
                if meta is not None:
                    meta["finish_reason"] = getattr(s_choice, "finish_reason", None)
                content = _strip_raw_tool_markup((s_choice.message.content or "").strip())
            else:
                content = _strip_raw_tool_markup(content)
            if meta is not None and tool_citations:
                meta["tool_citations"] = tool_citations
            return content, total_prompt, total_comp, tool_count

        working.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })
        # Guarantee every declared tool_call_id receives a corresponding tool message.
        for idx_tc, tc in enumerate(tool_calls):
            if idx_tc >= _MAX_TOOLS_PER_ROUND:
                working.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": f"Tool call skipped: per-round limit ({_MAX_TOOLS_PER_ROUND}) reached.",
                })
                continue
            tool_count += 1
            output = _execute_tool(
                tc.function.name, tc.function.arguments,
                repo_path, vector_store, ast_index, embedder,
                commit_sha=commit_sha,
                tool_citations=tool_citations,
            )
            tool_notes.append((f"{tc.function.name}({tc.function.arguments})", output))
            working.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": output,
            })

    return "", total_prompt, total_comp, tool_count


def _fallback_answer(results: list[SearchResult], exc: Exception) -> str:
    lines = [f"- `{r.file_path}:{r.start_line}` — {r.name}" for r in results[:5]]
    body = "\n".join(lines) if lines else "（未检索到相关代码）"
    hint = ""
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        hint = "\n\n提示：请检查 LLM_API_KEY 与模型权限配置。"
    return (
        "⚠️ 模型服务暂时不可用，已为你返回最相关的代码位置，可直接查看：\n\n"
        f"{body}\n\n（错误：{type(exc).__name__}）{hint}"
    )


def _repo_revision(repo_path: str) -> str:
    root = Path(repo_path)
    try:
        out = subprocess.run(
            ["git", "-C", repo_path, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    if root.exists():
        try:
            return f"fp:{source_fingerprint(root)[:20]}"
        except OSError:
            pass
    return "unknown"


def _cache_key(repo_name: str, repo_path: str, query: str, settings: Settings,
               history: list[dict] | None, recall: list[dict] | None,
               model: str | None = None,
               index_version: str = "",
               scope: dict | None = None) -> str:
    context = "|".join(
        f"{m.get('role', '')}:{m.get('content') or m.get('text') or ''}"
        for m in list(history or []) + list(recall or [])
    )
    eff_scope = scope
    if eff_scope is None:
        root = Path(repo_path)
        if root.exists():
            try:
                eff_scope = load_repo_scope(root, settings.repo_cache_dir)
            except Exception:
                eff_scope = {}
        else:
            eff_scope = {}
    scope_sig = json.dumps(eff_scope or {}, sort_keys=True, ensure_ascii=False)
    rev = index_version or _repo_revision(repo_path)
    signature = "|".join([
        _CACHE_SCHEMA, _PROMPT_VERSION, model or settings.llm_model,
        settings.embedding_model, repo_name, rev, scope_sig, context,
    ])
    digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:20]
    return f"qa:{digest}:{query}"


def _pack_cached_result(answer: str, trace: dict) -> str:
    payload = {
        "v": 5,
        "answer": answer,
        "citations": trace.get("citations") or [],
        "commit_sha": trace.get("commit_sha") or "",
        "snapshot_id": trace.get("snapshot_id") or "",
        "route": trace.get("route") or "",
    }
    return json.dumps(payload, ensure_ascii=False)


def _unpack_cached_result(raw: str) -> dict:
    if isinstance(raw, str) and raw.startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "answer" in data:
                return {
                    "answer": str(data.get("answer") or ""),
                    "citations": data.get("citations") if isinstance(data.get("citations"), list) else [],
                    "commit_sha": str(data.get("commit_sha") or ""),
                    "snapshot_id": str(data.get("snapshot_id") or ""),
                    "route": str(data.get("route") or ""),
                }
        except ValueError:
            pass
    return {
        "answer": raw,
        "citations": [],
        "commit_sha": "",
        "snapshot_id": "",
        "route": "",
    }


def _open_cache(settings: Settings) -> Cache | None:
    try:
        return get_shared_cache(host=settings.redis_host, port=settings.redis_port)
    except Exception:
        return None


def _cache_get(cache: Cache | None, key: str) -> str | None:
    if cache is None or is_cache_circuit_open(cache):
        return None
    try:
        return cache.get(key)
    except Exception:
        mark_cache_failed(cache)
        return None


def _cache_set(cache: Cache | None, key: str, value: str, ttl: int = 86400) -> None:
    if cache is None or is_cache_circuit_open(cache):
        return
    try:
        cache.set(key, value, ttl=ttl)
    except Exception:
        mark_cache_failed(cache)


def _estimate_messages_tokens(messages: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages) // 4


def _build_citations(results: list[SearchResult], repo_path: str, commit_sha: str,
                     ast_index: ASTIndex | None = None) -> list[dict]:
    node_by_id = {n.node_id: n for n in ast_index.nodes} if ast_index is not None else {}
    citations: list[dict] = []
    for r in results:
        snap_node = node_by_id.get(r.node_id)
        snippet = _read_snippet(
            repo_path, r.file_path, r.start_line, r.end_line, max_lines=6,
            commit_sha=commit_sha,
            node_body=(snap_node.body if snap_node and snap_node.body else None),
        )
        citations.append({
            "name": r.name,
            "file_path": r.file_path,
            "start_line": r.start_line,
            "end_line": r.end_line,
            "score": round(float(r.score), 4),
            "commit_sha": commit_sha,
            "snippet": snippet[:400],
        })
    return citations


def _prepare_query(query: str, repo_path: str, vector_store: VectorStore,
                   ast_index: ASTIndex, embedder: Embedder, settings: Settings,
                   history: list[dict] | None, recall: list[dict] | None,
                   trace: dict, model: str | None = None,
                   commit_sha: str | None = None,
                   snapshot_id: str = "") -> tuple[list[SearchResult], list[dict]]:
    repo_name = repo_path.rstrip("/\\").split("/")[-1].split("\\")[-1]
    retrieval_query = _expand_followup_query(query, history)
    route = classify_query(query)
    overview = is_overview_query(query)
    k = 10 if overview else 5
    results = _retrieve(retrieval_query, vector_store, ast_index, embedder, route, k=k, overview=overview)
    project_map = build_project_map(ast_index.nodes)
    eff_commit = commit_sha if commit_sha else _repo_revision(repo_path)
    context = _build_context(results, repo_path, project_map, ast_index=ast_index, commit_sha=eff_commit)
    messages = _build_messages(query, context, overview, history, recall)
    citations = _build_citations(results, repo_path, eff_commit, ast_index=ast_index)
    logger.info(
        "QA repo=%s route=%s hits=%s context_chars=%d",
        repo_name,
        route,
        [(r.name, r.file_path, round(r.score, 3)) for r in results],
        len(context),
    )
    trace.update({
        "route": route,
        "overview": overview,
        "commit_sha": eff_commit,
        "snapshot_id": snapshot_id,
        "citations": citations,
        "retrieved": [
            {"name": r.name, "file_path": r.file_path, "file": r.file_path, "score": round(r.score, 3)}
            for r in results
        ],
        "context_chars": len(context),
        "context_tokens_est": _estimate_messages_tokens(messages),
        "llm_model": model or settings.llm_model,
        "cached": False,
    })
    return results, messages


def _record_cost(trace: dict, settings: Settings, answer: str,
                 prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
    trace["answer_len"] = len(answer)
    in_tok = prompt_tokens or (trace.get("context_tokens_est") or 0)
    out_tok = completion_tokens or (len(answer) // 4)
    trace["context_tokens_est"] = in_tok
    trace["cost_est"] = round(
        in_tok / 1000 * settings.llm_price_input_per_1k
        + out_tok / 1000 * settings.llm_price_output_per_1k,
        6,
    )


@dataclass
class _InflightSlot:
    event: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: Exception | None = None


_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT: dict[str, _InflightSlot] = {}


def _acquire_inflight(cache: Cache | None, cache_key: str) -> tuple[str, _InflightSlot | None, str | None]:
    """Singleflight coordinator for cache_key.

    Returns:
      ("hit", None, cached_raw) if cache already has a value,
      ("leader", slot, None) if caller owns computing and publishing this key,
      ("follower", slot, None) if caller should wait for an existing leader.
    """
    if cache is None or not cache_key:
        return "bypass", None, None
    cached_raw = _cache_get(cache, cache_key)
    if cached_raw:
        return "hit", None, cached_raw
    with _INFLIGHT_LOCK:
        existing = _INFLIGHT.get(cache_key)
        if existing is not None:
            return "follower", existing, None
        # Double-check cache under lock in case a leader just populated it.
        cached_raw = _cache_get(cache, cache_key)
        if cached_raw:
            return "hit", None, cached_raw
        slot = _InflightSlot()
        _INFLIGHT[cache_key] = slot
        return "leader", slot, None


def _finish_inflight(cache_key: str, slot: _InflightSlot | None, *,
                     result: dict | None = None, error: Exception | None = None) -> None:
    if slot is None:
        return
    slot.result = result
    slot.error = error
    with _INFLIGHT_LOCK:
        if _INFLIGHT.get(cache_key) is slot:
            _INFLIGHT.pop(cache_key, None)
    slot.event.set()


def _apply_cached_entry(trace: dict, entry: dict, *, commit_sha: str | None,
                        snapshot_id: str, coalesced: bool = False) -> str:
    trace.update({
        "cached": True,
        "coalesced": coalesced,
        "llm_ok": True,
        "status": "completed",
        "answer_len": len(entry["answer"]),
        "citations": list(entry.get("citations") or []),
        "commit_sha": entry.get("commit_sha") or (commit_sha or ""),
        "snapshot_id": entry.get("snapshot_id") or snapshot_id,
        "route": entry.get("route") or trace.get("route") or "",
    })
    return entry["answer"]


def process_query(query: str, repo_path: str, vector_store: VectorStore,
                  ast_index: ASTIndex, embedder: Embedder, settings: Settings,
                  history: list[dict] | None = None,
                  recall: list[dict] | None = None,
                  trace: dict | None = None,
                  model: str | None = None,
                  index_version: str = "",
                  commit_sha: str | None = None,
                  snapshot_id: str = "",
                  scope: dict | None = None) -> str:
    trace = trace if trace is not None else {}
    effective_model = model or settings.llm_model
    repo_name = repo_path.rstrip("/\\").split("/")[-1].split("\\")[-1]
    cache = _open_cache(settings)
    cache_key = _cache_key(
        repo_name, repo_path, query, settings, history, recall, effective_model,
        index_version=index_version, scope=scope,
    ) if cache else ""

    role, slot, cached_raw = _acquire_inflight(cache, cache_key)
    if role == "hit" and cached_raw:
        return _apply_cached_entry(trace, _unpack_cached_result(cached_raw),
                                   commit_sha=commit_sha, snapshot_id=snapshot_id)
    if role == "follower" and slot is not None:
        slot.event.wait()
        if slot.result is not None and slot.error is None:
            return _apply_cached_entry(trace, slot.result, commit_sha=commit_sha,
                                       snapshot_id=snapshot_id, coalesced=True)
        # Leader failed or degraded: check cache once, otherwise run independently without holding slot.
        retry_cached = _cache_get(cache, cache_key)
        if retry_cached:
            return _apply_cached_entry(trace, _unpack_cached_result(retry_cached),
                                       commit_sha=commit_sha, snapshot_id=snapshot_id, coalesced=True)
        slot = None

    leader_result: dict | None = None
    leader_error: Exception | None = None
    try:
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        results, messages = _prepare_query(
            query, repo_path, vector_store, ast_index, embedder, settings, history, recall, trace,
            effective_model, commit_sha=commit_sha, snapshot_id=snapshot_id,
        )

        started = time.perf_counter()
        degraded = False
        status = "completed"
        prompt_tokens = 0
        completion_tokens = 0
        chat_meta: dict = {}
        try:
            try:
                answer, prompt_tokens, completion_tokens, _tool_calls = _run_react_chat(
                    client, effective_model, messages,
                    repo_path, vector_store, ast_index, embedder,
                    timeout=settings.llm_timeout, retries=settings.llm_retries,
                    meta=chat_meta,
                    commit_sha=trace.get("commit_sha") or commit_sha,
                )
            except TypeError:
                # Compatibility with unit test doubles that omit the optional meta/commit_sha kwargs.
                answer, prompt_tokens, completion_tokens, _tool_calls = _run_react_chat(
                    client, effective_model, messages,
                    repo_path, vector_store, ast_index, embedder,
                    timeout=settings.llm_timeout, retries=settings.llm_retries,
                )
            finish_reason = chat_meta.get("finish_reason")
            if finish_reason:
                trace["finish_reason"] = finish_reason
            if chat_meta.get("tool_citations"):
                trace["citations"] = _merge_citations(trace.get("citations") or [], chat_meta["tool_citations"])
            if finish_reason == "length":
                degraded = True
                status = "partial"
                trace["llm_ok"] = False
                trace["llm_error"] = "OutputTruncated(finish_reason=length)"
            elif finish_reason == "content_filter":
                degraded = True
                status = "partial" if answer else "failed"
                trace["llm_ok"] = False
                trace["llm_error"] = "ContentFiltered(finish_reason=content_filter)"
            elif not (answer or "").strip():
                degraded = True
                status = "failed"
                trace["llm_ok"] = False
                trace["llm_error"] = "EmptyModelResponse"
            else:
                trace["llm_ok"] = True
        except Exception as exc:
            degraded = True
            status = "failed"
            trace["llm_ok"] = False
            trace["llm_error"] = f"{type(exc).__name__}: {exc}"[:200]
            trace["fallback"] = True
            logger.error("LLM failed, degrading to retrieval list: %s", exc)
            answer = _fallback_answer(results, exc)
        finally:
            trace["status"] = status
            trace["llm_latency_ms"] = int((time.perf_counter() - started) * 1000)

        _record_cost(trace, settings, answer, prompt_tokens, completion_tokens)
        if not degraded and status == "completed" and answer:
            _cache_set(cache, cache_key, _pack_cached_result(answer, trace))
            leader_result = {
                "answer": answer,
                "citations": list(trace.get("citations") or []),
                "commit_sha": trace.get("commit_sha") or "",
                "snapshot_id": trace.get("snapshot_id") or "",
                "route": trace.get("route") or "",
            }
        return answer
    except Exception as exc:
        leader_error = exc
        raise
    finally:
        if role == "leader":
            _finish_inflight(cache_key, slot, result=leader_result, error=leader_error)


def _format_tool_status(name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args or "{}")
    except ValueError:
        args = {}
    if name == "read_file":
        return f"正在读取 {args.get('file_path') or '源码文件'}..."
    if name == "search_code":
        return f"正在补充检索：{args.get('query') or '相关代码'}..."
    if name == "find_callers":
        return f"正在查找 {args.get('symbol') or '函数'} 的调用方..."
    return f"正在调用工具 {name}..."


def _create_stream_completion(client: OpenAI, model: str, messages: list[dict],
                              timeout: float, tools: list[dict] | None):
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "timeout": timeout,
        "stream": True,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    try:
        return client.chat.completions.create(**kwargs)
    except BadRequestError:
        if tools:
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            return client.chat.completions.create(**kwargs)
        raise
    except Exception as exc:
        if getattr(exc, "status_code", None) == 400 and tools:
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            return client.chat.completions.create(**kwargs)
        raise


def _close_stream_quietly(stream) -> None:
    close_fn = getattr(stream, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def stream_query_events(query: str, repo_path: str, vector_store: VectorStore,
                        ast_index: ASTIndex, embedder: Embedder, settings: Settings,
                        history: list[dict] | None = None,
                        recall: list[dict] | None = None,
                        trace: dict | None = None,
                        model: str | None = None,
                        enable_tools: bool = True,
                        cancel_event=None,
                        index_version: str = "",
                        commit_sha: str | None = None,
                        snapshot_id: str = "",
                        scope: dict | None = None) -> Iterator[dict]:
    """Stream structured events ({type: status|chunk, ...}) with ReAct tools and cooperative cancellation."""
    trace = trace if trace is not None else {}
    effective_model = model or settings.llm_model
    repo_name = repo_path.rstrip("/\\").split("/")[-1].split("\\")[-1]
    cache = _open_cache(settings)
    cache_key = _cache_key(
        repo_name, repo_path, query, settings, history, recall, effective_model,
        index_version=index_version, scope=scope,
    ) if cache else ""

    def _is_cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    role, slot, cached_raw = _acquire_inflight(cache, cache_key)
    if role == "hit" and cached_raw:
        ans = _apply_cached_entry(trace, _unpack_cached_result(cached_raw),
                                  commit_sha=commit_sha, snapshot_id=snapshot_id)
        yield {"type": "chunk", "content": ans}
        return
    if role == "follower" and slot is not None:
        while not slot.event.wait(timeout=0.05):
            if _is_cancelled():
                trace.update({"llm_ok": False, "status": "cancelled", "llm_error": "CancelledByClient"})
                return
        if slot.result is not None and slot.error is None:
            ans = _apply_cached_entry(trace, slot.result, commit_sha=commit_sha,
                                      snapshot_id=snapshot_id, coalesced=True)
            yield {"type": "chunk", "content": ans}
            return
        retry_cached = _cache_get(cache, cache_key)
        if retry_cached:
            ans = _apply_cached_entry(trace, _unpack_cached_result(retry_cached),
                                      commit_sha=commit_sha, snapshot_id=snapshot_id, coalesced=True)
            yield {"type": "chunk", "content": ans}
            return
        slot = None

    leader_result: dict | None = None
    leader_error: Exception | None = None
    try:
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        results, messages = _prepare_query(
            query, repo_path, vector_store, ast_index, embedder, settings, history, recall, trace,
            effective_model, commit_sha=commit_sha, snapshot_id=snapshot_id,
        )

        started = time.perf_counter()
        chunks: list[str] = []
        degraded = False
        status = "completed"
        last_finish_reason: str | None = None
        tool_count = 0
        working = list(messages)
        tool_notes: list[tuple[str, str]] = []
        tool_citations: list[dict] = []
        tools = _AGENT_TOOLS if enable_tools else None

        try:
            for round_idx in range(_MAX_TOOL_ROUNDS):
                if _is_cancelled():
                    status = "cancelled"
                    degraded = True
                    break
                use_tools = tools if round_idx < _MAX_TOOL_ROUNDS - 1 else None
                req_messages = (
                    _build_synthesis_messages(messages, tool_notes)
                    if (use_tools is None and tool_notes)
                    else working
                )
                stream = _create_stream_completion(
                    client, effective_model, req_messages, timeout=settings.llm_timeout, tools=use_tools
                )
                round_text: list[str] = []
                tc_acc: dict[int, dict] = {}
                round_finish_reason: str | None = None
                dsml_leaked = False

                try:
                    for event in stream:
                        if _is_cancelled():
                            status = "cancelled"
                            degraded = True
                            _close_stream_quietly(stream)
                            break
                        choices = getattr(event, "choices", None) or []
                        if not choices:
                            continue
                        fr = getattr(choices[0], "finish_reason", None)
                        if fr:
                            round_finish_reason = str(fr)
                        delta = getattr(choices[0], "delta", None)
                        if delta is None:
                            continue
                        piece = getattr(delta, "content", None)
                        if piece:
                            round_text.append(piece)
                            joined = "".join(round_text)
                            if _has_raw_tool_markup(joined):
                                dsml_leaked = True
                                _close_stream_quietly(stream)
                                break
                            chunks.append(piece)
                            yield {"type": "chunk", "content": piece}

                        delta_tcs = getattr(delta, "tool_calls", None) or []
                        for dtc in delta_tcs:
                            idx = getattr(dtc, "index", 0)
                            idx = 0 if idx is None else int(idx)
                            entry = tc_acc.setdefault(idx, {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                            if getattr(dtc, "id", None):
                                entry["id"] = dtc.id
                            fn = getattr(dtc, "function", None)
                            if fn is not None:
                                if getattr(fn, "name", None):
                                    entry["function"]["name"] += fn.name
                                if getattr(fn, "arguments", None):
                                    entry["function"]["arguments"] += fn.arguments
                finally:
                    if status == "cancelled" or dsml_leaked:
                        _close_stream_quietly(stream)

                if round_finish_reason:
                    last_finish_reason = round_finish_reason

                if status == "cancelled":
                    break

                ordered_tcs = [
                    tc_acc[i] for i in sorted(tc_acc)
                    if tc_acc[i]["function"]["name"]
                ]
                if not ordered_tcs or not use_tools or round_finish_reason == "length":
                    # If a model leaked DSML or returned empty after gathering tool notes, run clean flattened synthesis.
                    if (dsml_leaked or not "".join(chunks).strip()) and tool_notes and req_messages is working:
                        synth_stream = _create_stream_completion(
                            client, effective_model, _build_synthesis_messages(messages, tool_notes),
                            timeout=settings.llm_timeout, tools=None,
                        )
                        try:
                            for ev2 in synth_stream:
                                if _is_cancelled():
                                    status = "cancelled"
                                    degraded = True
                                    _close_stream_quietly(synth_stream)
                                    break
                                ch2 = getattr(ev2, "choices", None) or []
                                if not ch2:
                                    continue
                                fr2 = getattr(ch2[0], "finish_reason", None)
                                if fr2:
                                    last_finish_reason = str(fr2)
                                d2 = getattr(ch2[0], "delta", None)
                                p2 = getattr(d2, "content", None) if d2 is not None else None
                                if p2 and not _has_raw_tool_markup(p2):
                                    chunks.append(p2)
                                    yield {"type": "chunk", "content": p2}
                        finally:
                            if status == "cancelled":
                                _close_stream_quietly(synth_stream)
                    break

                for pos, tc in enumerate(ordered_tcs):
                    if not tc["id"]:
                        tc["id"] = f"call_{round_idx}_{pos}"

                working.append({
                    "role": "assistant",
                    "content": "".join(round_text),
                    "tool_calls": ordered_tcs,
                })
                # Guarantee every declared tool_call_id receives a tool result message.
                for idx_tc, tc in enumerate(ordered_tcs):
                    if _is_cancelled():
                        status = "cancelled"
                        degraded = True
                        break
                    if idx_tc >= _MAX_TOOLS_PER_ROUND:
                        working.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": f"Tool call skipped: per-round limit ({_MAX_TOOLS_PER_ROUND}) reached.",
                        })
                        continue
                    tool_count += 1
                    fn_name = tc["function"]["name"]
                    fn_args = tc["function"]["arguments"]
                    yield {"type": "status", "message": _format_tool_status(fn_name, fn_args)}
                    output = _execute_tool(
                        fn_name, fn_args, repo_path, vector_store, ast_index, embedder,
                        commit_sha=trace.get("commit_sha") or commit_sha,
                        tool_citations=tool_citations,
                    )
                    tool_notes.append((f"{fn_name}({fn_args})", output))
                    working.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": output,
                    })
                if status == "cancelled":
                    break

            if last_finish_reason:
                trace["finish_reason"] = last_finish_reason

            if status == "cancelled":
                trace["llm_ok"] = False
                trace["llm_error"] = "CancelledByClient"
                trace["tool_calls"] = tool_count
            elif last_finish_reason == "length":
                degraded = True
                status = "partial"
                trace["llm_ok"] = False
                trace["llm_error"] = "OutputTruncated(finish_reason=length)"
                trace["tool_calls"] = tool_count
            elif last_finish_reason == "content_filter":
                degraded = True
                status = "partial" if chunks else "failed"
                trace["llm_ok"] = False
                trace["llm_error"] = "ContentFiltered(finish_reason=content_filter)"
                trace["tool_calls"] = tool_count
            elif not "".join(chunks).strip():
                degraded = True
                status = "failed"
                trace["llm_ok"] = False
                trace["llm_error"] = "EmptyModelResponse"
                trace["tool_calls"] = tool_count
            else:
                trace["llm_ok"] = True
                trace["tool_calls"] = tool_count
                status = "completed"
        except Exception as exc:
            degraded = True
            trace["llm_ok"] = False
            trace["llm_error"] = f"{type(exc).__name__}: {exc}"[:200]
            trace["fallback"] = True
            trace["tool_calls"] = tool_count
            logger.error("LLM stream failed, degrading/marking status: %s", exc)
            if chunks:
                status = "partial"
            else:
                status = "failed"
                fb = _fallback_answer(results, exc)
                chunks.append(fb)
                yield {"type": "chunk", "content": fb}
        finally:
            if tool_citations:
                trace["citations"] = _merge_citations(trace.get("citations") or [], tool_citations)
            trace["status"] = status
            trace["llm_latency_ms"] = int((time.perf_counter() - started) * 1000)

        answer = "".join(chunks)
        _record_cost(trace, settings, answer)
        if not degraded and status == "completed" and answer:
            _cache_set(cache, cache_key, _pack_cached_result(answer, trace))
            leader_result = {
                "answer": answer,
                "citations": list(trace.get("citations") or []),
                "commit_sha": trace.get("commit_sha") or "",
                "snapshot_id": trace.get("snapshot_id") or "",
                "route": trace.get("route") or "",
            }
    except Exception as exc:
        leader_error = exc
        raise
    finally:
        if role == "leader":
            _finish_inflight(cache_key, slot, result=leader_result, error=leader_error)


def process_query_stream(query: str, repo_path: str, vector_store: VectorStore,
                         ast_index: ASTIndex, embedder: Embedder, settings: Settings,
                         history: list[dict] | None = None,
                         recall: list[dict] | None = None,
                         trace: dict | None = None,
                         model: str | None = None) -> Iterator[str]:
    """Stream answer text chunks for SSE endpoints; populates trace in-place."""
    for event in stream_query_events(
        query, repo_path, vector_store, ast_index, embedder, settings,
        history=history, recall=recall, trace=trace, model=model,
    ):
        if event.get("type") == "chunk" and event.get("content"):
            yield event["content"]