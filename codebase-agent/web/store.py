from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_TS_LOCK = threading.Lock()
_LAST_TS_US = 0


def _now() -> str:
    # Monotonic microsecond ISO timestamp so sub-ms WAL writes always preserve strict ordering on Windows.
    global _LAST_TS_US
    now_us = int(datetime.now(timezone.utc).timestamp() * 1_000_000)
    with _TS_LOCK:
        if now_us <= _LAST_TS_US:
            now_us = _LAST_TS_US + 1
        _LAST_TS_US = now_us
    return (_EPOCH_UTC + timedelta(microseconds=now_us)).isoformat(timespec="microseconds")


class ConversationStore:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._write_lock = threading.Lock()
        self._init()

    def _get_conn(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is not None:
            return con
        con = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA temp_store=MEMORY")
        self._local.con = con
        with self._conns_lock:
            self._conns.append(con)
        return con

    @contextmanager
    def _conn(self, *, write: bool = True):
        con = self._get_conn()
        if write:
            with self._write_lock:
                with con:
                    yield con
        else:
            yield con

    def close(self) -> None:
        with self._conns_lock:
            conns, self._conns = self._conns, []
        for con in conns:
            try:
                con.close()
            except Exception:
                pass
        self._local = threading.local()

    def _init(self) -> None:
        parent = Path(self.db_path).parent
        if str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute(
                "CREATE TABLE IF NOT EXISTS conversations ("
                "id TEXT PRIMARY KEY, repo TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL, "
                "role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS query_traces ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, repo TEXT, "
                "conversation_id TEXT, context_conversation_id TEXT, question TEXT, "
                "route TEXT, overview INTEGER, retrieved TEXT, context_chars INTEGER, "
                "context_tokens_est INTEGER, llm_model TEXT, llm_latency_ms INTEGER, "
                "llm_ok INTEGER, llm_error TEXT, cached INTEGER, answer_len INTEGER, "
                "cost_est REAL, fallback INTEGER)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS answer_feedback ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, repo TEXT, "
                "conversation_id TEXT, trace_id INTEGER, question TEXT, rating INTEGER NOT NULL, comment TEXT)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS tasks ("
                "task_id TEXT PRIMARY KEY, repo_name TEXT NOT NULL, status TEXT NOT NULL, "
                "created_at REAL NOT NULL, finished_at REAL, result_json TEXT, error TEXT, status_code INTEGER)"
            )
            for table, column, kind in (
                ("query_traces", "cost_est", "REAL"),
                ("query_traces", "fallback", "INTEGER"),
                ("answer_feedback", "trace_id", "INTEGER"),
                ("conversations", "workspace_id", "TEXT NOT NULL DEFAULT 'default'"),
                ("query_traces", "workspace_id", "TEXT NOT NULL DEFAULT 'default'"),
                ("answer_feedback", "workspace_id", "TEXT NOT NULL DEFAULT 'default'"),
                ("tasks", "workspace_id", "TEXT NOT NULL DEFAULT 'default'"),
            ):
                try:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
                except sqlite3.OperationalError:
                    pass
            con.execute("CREATE INDEX IF NOT EXISTS idx_conversations_repo ON conversations(repo)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_conversations_ws ON conversations(workspace_id, updated_at)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_messages_conv_id ON messages(conversation_id)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_traces_ts ON query_traces(ts)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_traces_ws_ts ON query_traces(workspace_id, ts)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_traces_conv ON query_traces(conversation_id)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_feedback_ts ON answer_feedback(ts)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_feedback_ws_ts ON answer_feedback(workspace_id, ts)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_feedback_trace ON answer_feedback(trace_id)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status, created_at)")

    def add_trace(self, trace: dict, workspace_id: str = "default") -> int:
        ws = trace.get("workspace_id") or workspace_id or "default"
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO query_traces (ts, repo, conversation_id, context_conversation_id, "
                "question, route, overview, retrieved, context_chars, context_tokens_est, "
                "llm_model, llm_latency_ms, llm_ok, llm_error, cached, answer_len, "
                "cost_est, fallback, workspace_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    trace.get("ts") or _now(),
                    trace.get("repo"),
                    trace.get("conversation_id"),
                    trace.get("context_conversation_id"),
                    trace.get("question"),
                    trace.get("route"),
                    1 if trace.get("overview") else 0,
                    json.dumps(trace.get("retrieved") or [], ensure_ascii=False),
                    trace.get("context_chars"),
                    trace.get("context_tokens_est"),
                    trace.get("llm_model"),
                    trace.get("llm_latency_ms"),
                    1 if trace.get("llm_ok") else 0,
                    trace.get("llm_error"),
                    1 if trace.get("cached") else 0,
                    trace.get("answer_len"),
                    trace.get("cost_est"),
                    1 if trace.get("fallback") else 0,
                    ws,
                ),
            )
            return int(cur.lastrowid)

    def recent_traces(self, limit: int = 50, workspace_id: str = "default") -> list[dict]:
        with self._conn(write=False) as con:
            rows = con.execute(
                "SELECT * FROM query_traces WHERE workspace_id = ? ORDER BY id DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_feedback(self, fb: dict, workspace_id: str = "default") -> None:
        ws = fb.get("workspace_id") or workspace_id or "default"
        with self._conn() as con:
            con.execute(
                "INSERT INTO answer_feedback (ts, repo, conversation_id, trace_id, question, rating, comment, workspace_id) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    fb.get("ts") or _now(),
                    fb.get("repo"),
                    fb.get("conversation_id"),
                    fb.get("trace_id"),
                    fb.get("question"),
                    int(fb.get("rating", 0)),
                    fb.get("comment"),
                    ws,
                ),
            )

    def metrics_summary(self, days: int = 7, workspace_id: str = "default") -> dict:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._conn(write=False) as con:
            rows = con.execute(
                "SELECT * FROM query_traces WHERE workspace_id = ? AND ts >= ?", (workspace_id, since)
            ).fetchall()
            fbs = con.execute(
                "SELECT rating FROM answer_feedback WHERE workspace_id = ? AND ts >= ?", (workspace_id, since)
            ).fetchall()
        n = len(rows)
        lat = sorted(r["llm_latency_ms"] for r in rows if r["llm_latency_ms"] is not None)
        cached = sum(1 for r in rows if r["cached"])
        errs = sum(1 for r in rows if r["llm_ok"] == 0)
        routes: dict[str, int] = {}
        for r in rows:
            key = r["route"] or "unknown"
            routes[key] = routes.get(key, 0) + 1

        def pct(p: float):
            if not lat:
                return None
            return lat[min(len(lat) - 1, int(round((len(lat) - 1) * p)))]

        up = sum(1 for f in fbs if f["rating"] > 0)
        down = sum(1 for f in fbs if f["rating"] < 0)
        return {
            "days": days,
            "queries": n,
            "cached": cached,
            "llm_errors": errs,
            "fallbacks": sum(1 for r in rows if r["fallback"]),
            "cost_total": round(sum(r["cost_est"] or 0 for r in rows), 6),
            "success_rate": round((n - errs) / n, 3) if n else None,
            "cache_rate": round(cached / n, 3) if n else None,
            "latency_p50_ms": pct(0.5),
            "latency_p95_ms": pct(0.95),
            "avg_context_chars": int(sum(r["context_chars"] or 0 for r in rows) / n) if n else None,
            "routes": routes,
            "feedback_up": up,
            "feedback_down": down,
            "feedback_good_rate": round(up / (up + down), 3) if (up + down) else None,
        }

    def create(self, repo: str, title: str = "", workspace_id: str = "default") -> str:
        conv_id = uuid.uuid4().hex
        now = _now()
        with self._conn() as con:
            con.execute(
                "INSERT INTO conversations (id, repo, title, created_at, updated_at, workspace_id) VALUES (?,?,?,?,?,?)",
                (conv_id, repo, title, now, now, workspace_id),
            )
        return conv_id

    def list(self, workspace_id: str = "default") -> list[dict]:
        with self._conn(write=False) as con:
            rows = con.execute(
                "SELECT id, repo, title, created_at, updated_at "
                "FROM conversations WHERE workspace_id = ? ORDER BY updated_at DESC",
                (workspace_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, conv_id: str, workspace_id: str | None = None) -> dict | None:
        with self._conn(write=False) as con:
            if workspace_id is not None:
                row = con.execute(
                    "SELECT id, repo, title, created_at, updated_at FROM conversations WHERE id = ? AND workspace_id = ?",
                    (conv_id, workspace_id),
                ).fetchone()
            else:
                row = con.execute(
                    "SELECT id, repo, title, created_at, updated_at FROM conversations WHERE id = ?",
                    (conv_id,),
                ).fetchone()
            if row is None:
                return None
            msgs = con.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
        conversation = dict(row)
        conversation["messages"] = [dict(m) for m in msgs]
        return conversation

    def belongs_to(self, conv_id: str, workspace_id: str) -> bool:
        with self._conn(write=False) as con:
            row = con.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND workspace_id = ?",
                (conv_id, workspace_id),
            ).fetchone()
        return row is not None

    def trace_belongs_to(self, trace_id: int, workspace_id: str) -> bool:
        with self._conn(write=False) as con:
            row = con.execute(
                "SELECT 1 FROM query_traces WHERE id = ? AND workspace_id = ?",
                (trace_id, workspace_id),
            ).fetchone()
        return row is not None

    def has_other_workspace_conversations(self, repo: str, workspace_id: str) -> bool:
        with self._conn(write=False) as con:
            row = con.execute(
                "SELECT 1 FROM conversations WHERE repo = ? AND workspace_id != ? LIMIT 1",
                (repo, workspace_id),
            ).fetchone()
        return row is not None

    def add_message(self, conv_id: str, role: str, content: str,
                    workspace_id: str | None = None) -> int:
        now = _now()
        with self._conn() as con:
            if workspace_id is not None:
                owned = con.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND workspace_id = ?",
                    (conv_id, workspace_id),
                ).fetchone()
                if not owned:
                    raise PermissionError(f"Conversation '{conv_id}' does not belong to workspace '{workspace_id}'")
            cur = con.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conv_id, role, content, now),
            )
            con.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
            return int(cur.lastrowid)

    def message_count(self, conv_id: str) -> int:
        with self._conn(write=False) as con:
            row = con.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?", (conv_id,)
            ).fetchone()
        return int(row["n"])

    def delete(self, conv_id: str, workspace_id: str | None = None) -> bool:
        with self._conn() as con:
            if workspace_id is not None:
                owned = con.execute(
                    "SELECT 1 FROM conversations WHERE id = ? AND workspace_id = ?", (conv_id, workspace_id)
                ).fetchone()
                if not owned:
                    return False
            con.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
            cur = con.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def delete_by_repo(self, repo: str, workspace_id: str | None = None) -> list[str]:
        with self._conn() as con:
            if workspace_id is not None:
                rows = con.execute(
                    "SELECT id FROM conversations WHERE repo = ? AND workspace_id = ?", (repo, workspace_id)
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT id FROM conversations WHERE repo = ?", (repo,)
                ).fetchall()
            conv_ids = [r["id"] for r in rows]
            if conv_ids:
                placeholders = ",".join("?" for _ in conv_ids)
                con.execute(f"DELETE FROM messages WHERE conversation_id IN ({placeholders})", conv_ids)
                con.execute(f"DELETE FROM conversations WHERE id IN ({placeholders})", conv_ids)
        return conv_ids

    def create_task(self, task_id: str, repo_name: str, created_at: float,
                    workspace_id: str = "default") -> dict:
        with self._conn() as con:
            con.execute(
                "INSERT INTO tasks (task_id, repo_name, status, created_at, workspace_id) VALUES (?,?,?,?,?)",
                (task_id, repo_name, "queued", created_at, workspace_id),
            )
        return {
            "task_id": task_id,
            "repo_name": repo_name,
            "status": "queued",
            "created_at": created_at,
            "finished_at": None,
            "result": None,
            "error": None,
            "status_code": None,
            "workspace_id": workspace_id,
        }

    def update_task(self, task_id: str, *, status: str | None = None,
                    result: dict | None = None, error: str | None = None,
                    status_code: int | None = None, finished_at: float | None = None) -> None:
        fields = []
        values = []
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if result is not None:
            fields.append("result_json = ?")
            values.append(json.dumps(result, ensure_ascii=False))
        if error is not None:
            fields.append("error = ?")
            values.append(error)
        if status_code is not None:
            fields.append("status_code = ?")
            values.append(status_code)
        if finished_at is not None:
            fields.append("finished_at = ?")
            values.append(finished_at)
        if not fields:
            return
        values.append(task_id)
        with self._conn() as con:
            con.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE task_id = ?", values)

    def get_task(self, task_id: str, workspace_id: str | None = None) -> dict | None:
        with self._conn(write=False) as con:
            if workspace_id is not None:
                row = con.execute(
                    "SELECT * FROM tasks WHERE task_id = ? AND workspace_id = ?", (task_id, workspace_id)
                ).fetchone()
            else:
                row = con.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        raw_res = d.pop("result_json", None)
        try:
            d["result"] = json.loads(raw_res) if raw_res else None
        except ValueError:
            d["result"] = None
        return d

    def prune_finished_tasks(self, keep: int = 100) -> int:
        with self._conn() as con:
            rows = con.execute(
                "SELECT task_id FROM tasks WHERE status IN ('done', 'failed') "
                "ORDER BY created_at DESC LIMIT -1 OFFSET ?",
                (max(0, keep),),
            ).fetchall()
            ids = [r["task_id"] for r in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                con.execute(f"DELETE FROM tasks WHERE task_id IN ({placeholders})", ids)
            return len(ids)

    def fail_interrupted_tasks(self, finished_at: float) -> int:
        with self._conn() as con:
            cur = con.execute(
                "UPDATE tasks SET status = 'failed', error = '服务重启导致后台任务中断', "
                "status_code = 500, finished_at = ? WHERE status IN ('queued', 'running')",
                (finished_at,),
            )
            return cur.rowcount