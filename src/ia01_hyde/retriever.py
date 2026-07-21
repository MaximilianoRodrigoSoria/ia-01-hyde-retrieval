"""IA-01 · Estrategias de recuperación: naive vs HyDE.

RAG naive: embebe la consulta y busca.
HyDE: le pide a un LLM un *documento hipotético* (una respuesta plausible), lo
embebe y busca con ese vector. La intuición: el documento hipotético comparte
vocabulario/forma con los pasajes reales, así que su embedding cae más cerca.

Ambas implementan el protocolo `Retriever`. HyDE degrada a naive si el LLM falla.
"""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ia_core.corpus import Passage
from ia_core.llm import LLMPort, StubLLM
from ia_core.vectorstore import VectorStore


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Passage, float]]: ...


class NaiveRetriever:
    name = "naive"

    def __init__(self, store: VectorStore) -> None:
        self.store = store

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        return self.store.search(query, k)


class HydeRetriever:
    name = "hyde"

    def __init__(self, store: VectorStore, llm: LLMPort, n: int = 1) -> None:
        self.store = store
        self.llm = llm
        self.n = max(1, n)

    def _hypothetical_docs(self, query: str) -> list[str]:
        prompt = (
            "Escribí un párrafo técnico que responda la siguiente consulta como si "
            "fueras la documentación del sistema. No importa si algún detalle es "
            f"inexacto.\n{StubLLM.HYDE_MARKER} {query}"
        )
        docs = []
        for _ in range(self.n):
            docs.append(self.llm.complete(prompt))
        return docs

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        try:
            docs = self._hypothetical_docs(query)
            vecs = self.store.embedder.embed(docs)
            qvec = vecs.mean(axis=0)
            norm = np.linalg.norm(qvec)
            if norm > 0:
                qvec = qvec / norm
            return self.store.search_vector(qvec, k)
        except Exception:
            # Fallback elegante: nunca dejamos al usuario sin resultados.
            return self.store.search(query, k)
