"""Embedding client with an on-disk cache.

Ollama's nomic-embed-text runs locally, which keeps the whole ablation
reproducible at zero API cost. The cache is keyed by a hash of (model, text) so
re-running the evaluation never re-embeds, and switching models does not
silently reuse the previous model's vectors.

Swapping to a hosted embedding API is a change to `_embed_batch` alone -- the
design doc calls for that before deployment, since Ollama's RAM floor is what
would otherwise keep this project off every free tier.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

OLLAMA = "http://localhost:11434/api/embed"
MODEL = "nomic-embed-text"
DIMS = 768
CACHE_DIR = Path(__file__).parent.parent / "cache"

# nomic handles 8192 tokens, but complaint narratives run long and the tail is
# usually procedural boilerplate. Truncating keeps throughput sane.
MAX_CHARS = 4000


def _key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


class Embedder:
    def __init__(self, model: str = MODEL, cache_dir: Path = CACHE_DIR) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.store = cache_dir / f"{model.replace(':', '_').replace('/', '_')}.npz"
        self._vectors: dict[str, np.ndarray] = {}
        if self.store.exists():
            with np.load(self.store) as data:
                self._vectors = {k: data[k] for k in data.files}

    def __len__(self) -> int:
        return len(self._vectors)

    def _embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        payload = json.dumps(
            {"model": self.model, "input": [t[:MAX_CHARS] for t in texts]}
        ).encode()
        request = urllib.request.Request(
            OLLAMA, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            body = json.load(response)
        vectors = body.get("embeddings") or []
        if len(vectors) != len(texts):
            raise RuntimeError(f"expected {len(texts)} embeddings, got {len(vectors)}")
        return [np.asarray(v, dtype=np.float32) for v in vectors]

    def embed(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        progress: bool = False,
        checkpoint_every: int = 500,
    ) -> np.ndarray:
        keys = [_key(self.model, t) for t in texts]
        missing = [
            (key, text)
            for key, text in dict(zip(keys, texts)).items()
            if key not in self._vectors
        ]

        since_checkpoint = 0
        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            for vector, (key, _) in zip(self._embed_batch([t for _, t in chunk]), chunk):
                self._vectors[key] = vector

            done = min(start + batch_size, len(missing))
            since_checkpoint += len(chunk)
            # Checkpoint mid-run. Embedding the corpus on CPU takes tens of
            # minutes; flushing only at the end means an interruption throws all
            # of it away and, worse, that a long run shows no sign of progress.
            if since_checkpoint >= checkpoint_every:
                self.flush()
                since_checkpoint = 0
            if progress:
                print(f"\r  embedding {done}/{len(missing)}", end="", flush=True)

        if missing:
            self.flush()
            if progress:
                print()

        return np.vstack([self._vectors[key] for key in keys])

    def flush(self) -> None:
        """Write the cache atomically.

        np.savez writes in place, so a reader that opens the file mid-write gets
        a truncated archive and a BadZipFile, and two writers can leave one that
        is permanently broken. Writing to a unique temp file and renaming makes
        the swap atomic on POSIX: readers see either the old cache or the new
        one, never a half-written one.
        """
        temporary = self.store.with_suffix(f".{os.getpid()}.tmp.npz")
        try:
            with temporary.open("wb") as handle:
                np.savez(handle, **self._vectors)
            os.replace(temporary, self.store)
        finally:
            temporary.unlink(missing_ok=True)


def normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows so a dot product is cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)
