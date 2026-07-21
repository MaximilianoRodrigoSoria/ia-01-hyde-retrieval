"""Vector store en memoria (cosine = dot sobre vectores normalizados).

Filesystem-first: `save`/`load` persisten a `vectors.npy` + `passages.jsonl`,
el mismo formato que usa mk5-toolkit.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .corpus import Passage
from .embeddings import Embedder


class VectorStore:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._passages: list[Passage] = []
        self._matrix: np.ndarray = np.zeros((0, embedder.dim), dtype=np.float64)

    def __len__(self) -> int:
        return len(self._passages)

    def index(self, passages: Sequence[Passage]) -> "VectorStore":
        self._passages = list(passages)
        self._matrix = self.embedder.embed([p.text for p in self._passages])
        return self

    def search_vector(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Passage, float]]:
        if len(self) == 0:
            return []
        scores = self._matrix @ query_vec
        k = min(k, len(self._passages))
        # argsort desc; estable para reproducibilidad ante empates.
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._passages[i], float(scores[i])) for i in order]

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        qv = self.embedder.embed([query])[0]
        return self.search_vector(qv, k)

    # ---- persistencia estilo mk5-toolkit -------------------------------------
    def save(self, directory: str | Path) -> None:  # pragma: no cover - I/O
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self._matrix)
        with open(d / "passages.jsonl", "w", encoding="utf-8") as fh:
            for p in self._passages:
                fh.write(json.dumps(asdict(p) | {"tags": list(p.tags)}) + "\n")

    def load(self, directory: str | Path) -> "VectorStore":  # pragma: no cover - I/O
        d = Path(directory)
        self._matrix = np.load(d / "vectors.npy")
        self._passages = []
        with open(d / "passages.jsonl", encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                self._passages.append(
                    Passage(o["id"], o["service"], o["text"], tuple(o.get("tags", [])))
                )
        return self
