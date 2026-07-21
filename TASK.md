# IA-01 · HyDE sobre el ecosistema (retrieval aumentado con documento hipotético)

> Propuesta técnica independiente. Extiende la búsqueda semántica de `mk5-toolkit`
> con **HyDE (Hypothetical Document Embeddings)** y la mide contra RAG clásico
> sobre el corpus real de los 9 backends del portafolio.
> Estándar de calidad heredado de `base-api` (Java 21 + Spring Boot 4, hexagonal).

---

## 1. Contexto y objetivo

El toolkit ya indexa el ecosistema (servicios, endpoints, entidades, topics, ADRs)
y responde por similitud de significado con embeddings + vector store local. El
problema clásico del RAG *naive* es el **desajuste léxico entre la pregunta y el
documento**: una query corta como *"¿cómo reintenta un job fallido?"* embebe muy
distinto que el pasaje técnico que la responde en `async-job-engine`.

**HyDE** ataca ese desajuste: en lugar de embeber la query, se le pide a un LLM que
**genere una respuesta hipotética** (un documento plausible, aunque pueda contener
errores) y se embebe **ese** documento. El vector resultante cae mucho más cerca de
los pasajes reales, porque comparte vocabulario y forma con ellos.

**Objetivo:** implementar HyDE como estrategia de retrieval intercambiable dentro de
`mk5-toolkit` y **demostrar con métricas** (recall@k, MRR, nDCG) que mejora frente al
RAG directo sobre el corpus del ecosistema, sin romper la arquitectura filesystem-first.

## 2. Alcance

**In:** generación del documento hipotético, embedding e indexado compatible con el
vector store actual (`vectors.npy` + `passages.jsonl`), estrategia conmutable
(`--strategy naive|hyde`), set de evaluación con *ground truth*, reporte comparativo.

**Out:** entrenamiento de modelos, reranking (queda para IA-03), UI. El LLM generador
se consume por puerto (local vía IA-07 u OpenAI-compatible), no se hostea aquí.

## 3. Decisiones arquitectónicas (trade-offs)

| Decisión | Elección | Trade-off |
|----------|----------|-----------|
| Dónde vive HyDE | Nueva estrategia en la capa de retrieval de `buscar-semantica` | Reusa el vector store; cero migración de datos |
| Generación del doc hipotético | LLM por **puerto** (`HypotheticalDocPort`) | Local (IA-07, privacidad/GDPR) u OpenAI-compatible; intercambiable |
| Nº de hipótesis | 1 por defecto, N configurable (promedio de embeddings) | N>1 sube recall pero multiplica costo/latencia |
| Caché | Cache-aside por hash(query+modelo) | Evita regenerar en evaluaciones repetidas |
| Fallback | Si el LLM no responde → RAG naive | Degradación elegante, nunca deja al usuario sin resultados |

## 4. Arquitectura

```mermaid
flowchart LR
    Q[Query del usuario] --> GEN[HyDE Generator]
    GEN -->|prompt| LLM[(LLM por puerto<br/>local / API)]
    LLM -->|doc hipotético| EMB[Embedder<br/>fastembed / BGE]
    Q -.->|fallback naive| EMB
    EMB -->|vector| VS[(Vector store local<br/>vectors.npy + passages.jsonl)]
    VS --> TOPK[Top-k pasajes]
    TOPK --> CTX[Contexto para respuesta / RAG-chat]
    subgraph Eval
      GT["Ground truth Q→pasajes"] --> METRICS["recall@k · MRR · nDCG"]
      TOPK --> METRICS
    end
```

## 5. Stack por capa

- **Orquestación / ML (Python):** el propio `mk5-toolkit`; `fastembed` (o
  `sentence-transformers`) para embeddings; `numpy` para el store; sin servidor.
- **Puerto LLM:** cliente HTTP a un endpoint OpenAI-compatible → apunta al servicio
  de **IA-07 (embeddings/LLM self-hosted en la RTX 3070)** o a una API externa.
- **Exposición opcional (JVM):** si se quiere ofrecer como endpoint del ecosistema,
  un `retrieval-service` en Java 21 + Spring Boot 4 hexagonal, con `RetrievalPort` y
  adaptador que invoca al pipeline Python; Resilience4j (Retry + CircuitBreaker) sobre
  el puerto LLM; métricas Micrometer.
- **Observabilidad:** contadores de latencia de generación vs embedding vs búsqueda;
  histograma de recall por estrategia.

## 6. Contrato (CLI + opcional REST)

```
# CLI
buscar-semantica buscar "¿cómo reintenta un job fallido?" --strategy hyde --k 8
buscar-semantica eval --dataset eval/ecosistema.jsonl --strategies naive,hyde

# REST opcional
POST /v1/retrieval/search { "query": "...", "strategy": "hyde", "k": 8 }
→ 200 { "passages": [ { "id","service","score","text" } ], "strategy":"hyde" }
```

## 7. Roadmap por fases

1. **F1 — Puerto + generador HyDE:** `HypotheticalDocPort`, prompt template, caché,
   fallback a naive. *DoD:* devuelve top-k para ambas estrategias.
2. **F2 — Dataset de evaluación:** 30–50 preguntas reales del ecosistema con sus
   pasajes correctos (semilla manual + generación asistida revisada). *DoD:* `eval.jsonl`
   versionado.
3. **F3 — Métricas y reporte:** recall@k, MRR, nDCG; tabla comparativa naive vs HyDE;
   opción N-hipótesis. *DoD:* reporte reproducible en `ecosystem/eval/`.
4. **F4 — Exposición (opcional):** `retrieval-service` REST + Resilience4j + Micrometer.

## 8. Observabilidad, seguridad y testing

- **Seguridad/privacidad:** con IA-07 como backend, el corpus **nunca sale de tu red**
  (resuelve la preocupación GDPR ya planteada). Sin secretos en logs (`LogSanitizer`).
- **Testing:** unit del generador con LLM mockeado (WireMock/stub); test de regresión
  que falla si recall@k baja de un umbral; ArchUnit si se expone el servicio JVM.

## 9. Riesgos y mitigaciones

| Riesgo | Mitigación |
|--------|-----------|
| El doc hipotético alucina y desvía la búsqueda | HyDE tolera errores factuales (importa la forma, no la verdad); medir, no asumir |
| Latencia extra por la generación | Caché + N=1 por defecto; medir p95 |
| Corpus chico → mejoras marginales | Reportar honestamente; HyDE luce más con corpus grande/diverso |

## 10. Definition of Done

- [ ] Estrategia `hyde` conmutable y con fallback a `naive`.
- [ ] Dataset de evaluación versionado con ground truth.
- [ ] Reporte reproducible con recall@k / MRR / nDCG para ambas estrategias.
- [ ] LLM consumido por puerto (local o API), sin acoplar a un proveedor.
- [ ] Tests verdes; sin fugas de contexto sensible en logs.
