import hashlib
import json
import logging
import re
import subprocess
import time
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
from cache.redis_cache import Cache, get_shared_cache, mark_cache_failed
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


def _read_snippet(repo_path: str, file_path: str, start_line: int, end_line: int,
                  max_lines: int = _MAX_SNIPPET_LINES) -> str:
    full = Path(repo_path) / file_path
    if not full.exists():
        return ""
    end = min(end_line, start_line + max_lines - 1)
    return read_file_tool(str(full), start_line, end)


def _retrieve(query: str, vector_store: VectorStore, ast_index: ASTIndex,
              embedder: Embedder, route: str, k: int = 5,
              overview: bool = False) -> list[SearchResult]:
    if route == "exact":
        results = ast_index.search_by_name(_choose_identifier(query, ast_index))
        if results:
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
                   max_chars: int = _MAX_CONTEXT_CHARS) -> str:
    sections = []
    budget = max_chars
    if project_map:
        sec = f"## Project structure\n{project_map}"
        sections.append(sec)
        budget -= len(sec)
    blocks = []
    for r in results:
        if budget <= 200:
            break
        code = _read_snippet(repo_path, r.file_path, r.start_line, r.end_line)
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


def _execute_tool(name: str, raw_args: str, repo_path: str,
                  vector_store: VectorStore, ast_index: ASTIndex, embedder: Embedder) -> str:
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
        lines = []
        for h in hits:
            snippet = _read_snippet(repo_path, h.file_path, h.start_line, h.end_line, max_lines=30)
            lines.append(f"### {h.file_path}:{h.start_line} — {h.name}\n{snippet[:1000]}")
        return "\n\n".join(lines)[:4000]

    if name == "read_file":
        rel = str(args.get("file_path") or "").strip()
        start = max(1, int(args.get("start_line") or 1))
        end = max(start, min(start + 119, int(args.get("end_line") or (start + 99))))
        try:
            target = resolve_repo_file(Path(repo_path), rel)
        except Exception as exc:
            return f"Cannot read file: {exc}"
        return read_file_tool(str(target), start, end)[:4000]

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


def _run_react_chat(client: OpenAI, model: str, messages: list[dict],
                    repo_path: str, vector_store: VectorStore, ast_index: ASTIndex,
                    embedder: Embedder, timeout: float = 60, retries: int = 2,
                    enable_tools: bool = True,
                    meta: dict | None = None) -> tuple[str, int, int, int]:
    """Run up to _MAX_TOOL_ROUNDS of tool-assisted chat; returns (answer, prompt_tok, comp_tok, tool_calls)."""
    working = list(messages)
    total_prompt = 0
    total_comp = 0
    tool_count = 0
    tools = _AGENT_TOOLS if enable_tools else None

    for round_idx in range(_MAX_TOOL_ROUNDS):
        use_tools = tools if round_idx < _MAX_TOOL_ROUNDS - 1 else None
        response = _chat(client, model, working, timeout=timeout, retries=retries, tools=use_tools)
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
            return (msg.content or ""), total_prompt, total_comp, tool_count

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
            )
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
    if cache is None:
        return None
    try:
        return cache.get(key)
    except Exception:
        mark_cache_failed(cache)
        return None


def _cache_set(cache: Cache | None, key: str, value: str, ttl: int = 86400) -> None:
    if cache is None:
        return
    try:
        cache.set(key, value, ttl=ttl)
    except Exception:
        mark_cache_failed(cache)


def _estimate_messages_tokens(messages: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages) // 4


def _build_citations(results: list[SearchResult], repo_path: str, commit_sha: str) -> list[dict]:
    citations: list[dict] = []
    for r in results:
        snippet = _read_snippet(repo_path, r.file_path, r.start_line, r.end_line, max_lines=6)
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
    context = _build_context(results, repo_path, project_map, ast_index=ast_index)
    messages = _build_messages(query, context, overview, history, recall)
    eff_commit = commit_sha if commit_sha else _repo_revision(repo_path)
    citations = _build_citations(results, repo_path, eff_commit)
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
    cached_raw = _cache_get(cache, cache_key)
    if cached_raw:
        entry = _unpack_cached_result(cached_raw)
        trace.update({
            "cached": True,
            "llm_ok": True,
            "status": "completed",
            "answer_len": len(entry["answer"]),
            "citations": entry["citations"],
            "commit_sha": entry["commit_sha"] or (commit_sha or ""),
            "snapshot_id": entry["snapshot_id"] or snapshot_id,
            "route": entry["route"] or trace.get("route") or "",
        })
        return entry["answer"]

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
            )
        except TypeError:
            # Compatibility with unit test doubles that omit the optional meta kwarg.
            answer, prompt_tokens, completion_tokens, _tool_calls = _run_react_chat(
                client, effective_model, messages,
                repo_path, vector_store, ast_index, embedder,
                timeout=settings.llm_timeout, retries=settings.llm_retries,
            )
        finish_reason = chat_meta.get("finish_reason")
        if finish_reason:
            trace["finish_reason"] = finish_reason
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
    return answer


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
    cached_raw = _cache_get(cache, cache_key)
    if cached_raw:
        entry = _unpack_cached_result(cached_raw)
        trace.update({
            "cached": True,
            "llm_ok": True,
            "status": "completed",
            "answer_len": len(entry["answer"]),
            "citations": entry["citations"],
            "commit_sha": entry["commit_sha"] or (commit_sha or ""),
            "snapshot_id": entry["snapshot_id"] or snapshot_id,
            "route": entry["route"] or trace.get("route") or "",
        })
        yield {"type": "chunk", "content": entry["answer"]}
        return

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
    tools = _AGENT_TOOLS if enable_tools else None

    def _is_cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    try:
        for round_idx in range(_MAX_TOOL_ROUNDS):
            if _is_cancelled():
                status = "cancelled"
                degraded = True
                break
            use_tools = tools if round_idx < _MAX_TOOL_ROUNDS - 1 else None
            stream = _create_stream_completion(
                client, effective_model, working, timeout=settings.llm_timeout, tools=use_tools
            )
            round_text: list[str] = []
            tc_acc: dict[int, dict] = {}
            round_finish_reason: str | None = None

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
                if status == "cancelled":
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
                )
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
        trace["status"] = status
        trace["llm_latency_ms"] = int((time.perf_counter() - started) * 1000)

    answer = "".join(chunks)
    _record_cost(trace, settings, answer)
    if not degraded and status == "completed" and answer:
        _cache_set(cache, cache_key, _pack_cached_result(answer, trace))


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