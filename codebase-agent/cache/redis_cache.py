import hashlib
import time
from threading import Lock
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry


_POOL_LOCK = Lock()
_SHARED_CLIENTS: dict[tuple[str, int, int], "Cache"] = {}
_CIRCUIT_OPEN_UNTIL: dict[tuple[str, int, int], float] = {}
_DEFAULT_COOLDOWN_SEC = 60.0


class Cache:
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0,
                 socket_timeout: float = 0.5):
        self.host = host
        self.port = port
        self.db = db
        self.client = redis.Redis(
            host=host, port=port, db=db, decode_responses=True,
            socket_connect_timeout=socket_timeout, socket_timeout=socket_timeout,
            # Disable redis-py 8.x implicit connect retry backoff (~15s) so circuit breaker trips quickly.
            retry=Retry(NoBackoff(), 0),
        )

    def _make_key(self, key: str) -> str:
        return f"codebase-agent:{hashlib.md5(key.encode()).hexdigest()}"

    def get(self, key: str) -> str | None:
        val = self.client.get(self._make_key(key))
        return val

    def set(self, key: str, value: str, ttl: int = 3600):
        self.client.set(self._make_key(key), value, ex=ttl)

    def exists(self, key: str) -> bool:
        return self.client.exists(self._make_key(key)) > 0

    def close(self):
        self.client.close()

    def clear_db(self):
        self.client.flushdb()


def get_shared_cache(host: str = "localhost", port: int = 6379, db: int = 0) -> Cache | None:
    """Return a shared pooled Cache instance, or None while the circuit breaker is open."""
    endpoint = (host, port, db)
    now = time.monotonic()
    with _POOL_LOCK:
        if _CIRCUIT_OPEN_UNTIL.get(endpoint, 0.0) > now:
            return None
        cache = _SHARED_CLIENTS.get(endpoint)
        if cache is None:
            cache = Cache(host=host, port=port, db=db)
            _SHARED_CLIENTS[endpoint] = cache
        return cache


def is_cache_circuit_open(cache: Cache | None) -> bool:
    if cache is None or not hasattr(cache, "host"):
        return False
    endpoint = (cache.host, getattr(cache, "port", 6379), getattr(cache, "db", 0))
    with _POOL_LOCK:
        return _CIRCUIT_OPEN_UNTIL.get(endpoint, 0.0) > time.monotonic()


def mark_cache_failed(cache: Cache | None, cooldown: float = _DEFAULT_COOLDOWN_SEC) -> None:
    if cache is None or not hasattr(cache, "host"):
        return
    endpoint = (cache.host, getattr(cache, "port", 6379), getattr(cache, "db", 0))
    with _POOL_LOCK:
        _CIRCUIT_OPEN_UNTIL[endpoint] = time.monotonic() + cooldown


def reset_cache_circuit() -> None:
    with _POOL_LOCK:
        _CIRCUIT_OPEN_UNTIL.clear()
        for c in _SHARED_CLIENTS.values():
            try:
                c.close()
            except Exception:
                pass
        _SHARED_CLIENTS.clear()