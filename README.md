<p align="center">
<a href="https://www.linkedin.com/in/soriamaximilianorodrigo/" target="_blank" rel="noopener noreferrer">
<img width="100%" height="100%" src="docs/img/banner.gif" alt="ia-01-hyde-retrieval"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square" alt="Python-3.11+">
  <img src="https://img.shields.io/badge/RAG-HyDE-14B8A6?style=flat-square" alt="RAG-HyDE">
  <img src="https://img.shields.io/badge/Embeddings-vector_store-22D3EE?style=flat-square" alt="Embeddings-vector_store">
  <img src="https://img.shields.io/badge/tests-pytest-1DE9B6?style=flat-square" alt="tests-pytest">
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=1DE9B6&center=true&vCenter=true&width=820&lines=HyDE%3A+documento+hipot%C3%A9tico+antes+de+embeber;recall%40k+%C2%B7+MRR+%C2%B7+nDCG;puerto+LLM+intercambiable+%C2%B7+offline" alt="typing SVG">
</p>

<hr/>

<h1 align="center">ia-01-hyde-retrieval</h1>

<p align="center">
Retrieval aumentado con <b>HyDE</b>: en vez de embeber la consulta, genera una respuesta hipotética y embebe eso — y lo mide contra RAG naive.
</p>

## ¿Qué resuelve este proyecto?

El talón de Aquiles del RAG naive es el **desajuste léxico** entre una consulta corta y el pasaje técnico que la responde: embeben distinto y el recall cae. HyDE ataca eso pidiéndole a un LLM una *respuesta hipotética* (un documento plausible, aunque tenga errores) y embebiendo **ese** documento, que comparte vocabulario y forma con los pasajes reales. El proyecto implementa HyDE como estrategia intercambiable y **demuestra con métricas** (recall@k, MRR, nDCG) si mejora frente al RAG directo sobre el corpus del ecosistema.

## ¿Qué pasos sigue?

La consulta se transforma en un documento hipotético, se embebe y se busca por similitud; si el LLM falla, degrada a naive sin dejar al usuario sin resultados.

```mermaid
flowchart LR
    Q[Consulta] --> GEN[Genera doc hipotético]
    GEN -->|LLM por puerto| EMB[Embedder]
    Q -.->|fallback naive| EMB
    EMB --> VS[(Vector store)]
    VS --> TOPK[Top-k pasajes]
```

## Componentes principales

- **`HydeRetriever` / `NaiveRetriever`** — las dos estrategias comparables.
- **`ia_core.VectorStore`** — búsqueda coseno sobre vectores normalizados.
- **`ia_core.HashingEmbedder` (offline) / `RemoteEmbedder`** — embeddings por puerto.
- **`ia_core.StubLLM` / `OpenAICompatLLM`** — generación del doc hipotético por puerto.

## ¿Por qué así?

HyDE **tolera errores factuales** porque lo que importa es la forma, no la verdad del documento hipotético. Todo depende de puertos (`Embedder`, `LLMPort`), así que se pasa de offline a producción cambiando el adaptador, sin tocar la lógica. El fallback a naive garantiza resultados siempre.

## Uso

```bash
pip install -e ".[dev]"
pytest -q
```

> Parte del portafolio de **Maximiliano Rodrigo Soria** — capa de IA sobre el ecosistema
> de 9 backends. Corre **offline** (embedder por hashing + LLM stub deterministas);
> en producción se cambian los adaptadores por los reales (IA-07 local / API OpenAI-compatible)
> por los mismos puertos. Diseño y contrato completos en [`TASK.md`](./TASK.md).
