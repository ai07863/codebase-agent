from collections import OrderedDict
from threading import Lock


class Embedder:
    _QUERY_CACHE_MAX = 2048

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # Serialize CPU PyTorch inference to avoid thread oversubscription under high concurrency.
        self._encode_lock = Lock()
        self._cache_lock = Lock()
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Fast path: single short query text with bounded thread-safe LRU cache.
        if len(texts) == 1 and len(texts[0]) <= 1000:
            key = texts[0]
            with self._cache_lock:
                hit = self._query_cache.get(key)
                if hit is not None:
                    self._query_cache.move_to_end(key)
                    return [list(hit)]
            with self._encode_lock:
                # Re-check after acquiring lock in case an identical concurrent query just finished.
                with self._cache_lock:
                    hit = self._query_cache.get(key)
                    if hit is not None:
                        self._query_cache.move_to_end(key)
                        return [list(hit)]
                vectors = self.model.encode(texts, normalize_embeddings=True)
                vec = vectors[0].tolist()
            with self._cache_lock:
                self._query_cache[key] = vec
                self._query_cache.move_to_end(key)
                while len(self._query_cache) > self._QUERY_CACHE_MAX:
                    self._query_cache.popitem(last=False)
            return [list(vec)]

        with self._encode_lock:
            vectors = self.model.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vectors]