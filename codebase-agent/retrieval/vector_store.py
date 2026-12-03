import hashlib
import re
from dataclasses import dataclass
import chromadb
from chromadb.config import Settings as ChromaSettings
from code_parser.ast_parser import CodeNode
from embedding.embedder import Embedder


_COL_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def make_collection_name(repo_name: str, snapshot_id: str | None = None) -> str:
    """Build a Chroma-compliant collection name (3..63 chars, alphanumeric ends)."""
    if not snapshot_id:
        return f"code_nodes_{repo_name}"
    slug = _COL_SAFE_RE.sub("_", repo_name).strip("_-") or "repo"
    snap = _COL_SAFE_RE.sub("", snapshot_id)[:12] or "snap"
    max_slug = 63 - len("code_nodes_") - 2 - len(snap)
    slug = slug[:max(1, max_slug)].rstrip("_-") or "repo"
    return f"code_nodes_{slug}_v{snap}"


def delete_collection_quietly(persist_dir: str, collection_name: str) -> None:
    if not collection_name:
        return
    try:
        _get_client(persist_dir).delete_collection(collection_name)
    except Exception:
        pass


def list_repo_collections(persist_dir: str, repo_name: str) -> list[str]:
    """List default and versioned Chroma collections associated with a repository."""
    legacy = make_collection_name(repo_name)
    slug = _COL_SAFE_RE.sub("_", repo_name).strip("_-") or "repo"
    prefix = f"code_nodes_{slug[:36]}_v"
    found: list[str] = []
    try:
        for col in _get_client(persist_dir).list_collections():
            name = col if isinstance(col, str) else getattr(col, "name", "")
            if name == legacy or name.startswith(prefix):
                found.append(name)
    except Exception:
        pass
    return found


_EMBED_MAX_CHARS = 2000
_CHUNK_CHARS = 1200
_CHUNK_OVERLAP = 200
_EMBED_BATCH_SIZE = 256
_CHROMA_BATCH_SIZE = 1000


def _batched(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _node_text(node: CodeNode) -> str:
    parent = getattr(node, "parent_class", "") or ""
    parts = [node.file_path, parent, node.name, node.signature, node.docstring, node.body]
    return "\n".join(p for p in parts if p)[:_EMBED_MAX_CHARS]


def _node_full_text(node: CodeNode) -> str:
    parent = getattr(node, "parent_class", "") or ""
    parts = [node.file_path, parent, node.name, node.signature, node.docstring, node.body]
    return "\n".join(p for p in parts if p)


def _chunk_text(text: str, size: int = _CHUNK_CHARS, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks = [text[i:i + size] for i in range(0, len(text), step)]
    return chunks


def _chunk_hash(model_name: str, text: str) -> str:
    return hashlib.md5(f"{model_name}\0{text}".encode("utf-8")).hexdigest()


@dataclass
class SearchResult:
    node_id: str
    name: str
    file_path: str
    start_line: int
    end_line: int
    score: float


_CLIENTS: dict[str, "chromadb.ClientAPI"] = {}


def _get_client(persist_dir: str):
    client = _CLIENTS.get(persist_dir)
    if client is None:
        client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _CLIENTS[persist_dir] = client
    return client


class VectorStore:
    def __init__(self, repo_name: str = "default", persist_dir: str = "./data/chroma",
                 collection_name: str | None = None):
        self.client = _get_client(persist_dir)
        self._persist_dir = persist_dir
        self._repo_name = repo_name
        self.collection_name = collection_name or make_collection_name(repo_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def drop(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

    def add(self, nodes: list[CodeNode], embedder: Embedder):
        """Chunk long nodes; incrementally embed only new/changed chunks and prune stale IDs."""
        model_name = getattr(embedder, "model_name", "")
        entries = []  # (chunk_id, node, chunk_text)
        for node in nodes:
            for index, chunk in enumerate(_chunk_text(_node_full_text(node))):
                entries.append((f"{node.node_id}#{index}", node, chunk))

        ids = [entry[0] for entry in entries]
        hashes = {cid: _chunk_hash(model_name, chunk) for cid, _node, chunk in entries}

        existing_hash: dict[str, str | None] = {}
        for id_batch in _batched(ids, _CHROMA_BATCH_SIZE):
            existing = self.collection.get(ids=id_batch, include=["metadatas"])
            metas = existing.get("metadatas") or []
            for i, existing_id in enumerate(existing.get("ids", [])):
                meta = metas[i] if i < len(metas) else {}
                existing_hash[existing_id] = (meta or {}).get("hash")

        to_embed = [entry for entry in entries if existing_hash.get(entry[0]) != hashes[entry[0]]]
        for batch in _batched(to_embed, _EMBED_BATCH_SIZE):
            vectors = embedder.encode([entry[2] for entry in batch])
            self.collection.upsert(
                ids=[entry[0] for entry in batch],
                embeddings=vectors,
                metadatas=[{"type": entry[1].type, "name": entry[1].name,
                            "file_path": entry[1].file_path, "start_line": entry[1].start_line,
                            "end_line": entry[1].end_line, "node_id": entry[1].node_id,
                            "hash": hashes[entry[0]]} for entry in batch],
            )

        keep = set(ids)
        try:
            all_ids = set(self.collection.get(include=[])["ids"])
        except Exception:
            try:
                all_ids = set(self.collection.get()["ids"])
            except Exception:
                all_ids = set()
        stale = list(all_ids - keep)
        for stale_batch in _batched(stale, _CHROMA_BATCH_SIZE):
            self.collection.delete(ids=stale_batch)

    def search(self, query: str, embedder: Embedder, k: int = 5) -> list[SearchResult]:
        if self.collection.count() == 0:
            return []
        query_vec = embedder.encode([query])
        results = self.collection.query(query_embeddings=query_vec, n_results=max(k * 3, k))
        if not results["ids"] or not results["ids"][0]:
            return []
        best: dict[str, SearchResult] = {}
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i]
            node_id = meta.get("node_id", results["ids"][0][i])
            distance = results["distances"][0][i]
            current = best.get(node_id)
            if current is None or distance < current.score:
                best[node_id] = SearchResult(
                    node_id=node_id,
                    name=meta["name"],
                    file_path=meta["file_path"],
                    start_line=meta["start_line"],
                    end_line=meta["end_line"],
                    score=distance,
                )
        return sorted(best.values(), key=lambda r: r.score)[:k]