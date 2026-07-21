"""Corpus del ecosistema: pasajes indexables derivados de los 9 backends.

Un `Passage` es la unidad mínima de recuperación (RAG): un fragmento de contexto
con su servicio de origen. El loader lee un JSONL; si no se pasa ninguno, usa el
corpus de muestra embebido que describe los servicios reales del portafolio.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

ECOSYSTEM_SERVICES = [
    "async-job-engine", "identity-service", "realtime-gateway", "api-gateway",
    "file-storage-service", "payment-service", "url-shortener",
    "file-processing-service", "collab-chat",
]

_DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data" / "ecosystem_corpus.jsonl"


@dataclass(frozen=True)
class Passage:
    id: str
    service: str
    text: str
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"[{self.service}] {self.text}"


def load_corpus(path: str | Path | None = None) -> list[Passage]:
    """Carga pasajes desde un JSONL (`{"id","service","text","tags"?}` por línea)."""
    src = Path(path) if path else _DEFAULT_CORPUS
    passages: list[Passage] = []
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            passages.append(
                Passage(
                    id=obj["id"],
                    service=obj["service"],
                    text=obj["text"],
                    tags=tuple(obj.get("tags", [])),
                )
            )
    return passages


def passages_by_service(passages: Iterable[Passage]) -> dict[str, list[Passage]]:
    out: dict[str, list[Passage]] = {}
    for p in passages:
        out.setdefault(p.service, []).append(p)
    return out
