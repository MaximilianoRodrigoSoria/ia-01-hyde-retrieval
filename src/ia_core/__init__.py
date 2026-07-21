"""Núcleo compartido vendorizado (subset usado por este proyecto)."""
from .corpus import Passage, load_corpus, ECOSYSTEM_SERVICES
from .embeddings import Embedder, HashingEmbedder, RemoteEmbedder
from .vectorstore import VectorStore
from .llm import LLMPort, StubLLM, OpenAICompatLLM
__all__ = ['Passage', 'load_corpus', 'ECOSYSTEM_SERVICES', 'Embedder', 'HashingEmbedder', 'RemoteEmbedder', 'VectorStore', 'LLMPort', 'StubLLM', 'OpenAICompatLLM']
