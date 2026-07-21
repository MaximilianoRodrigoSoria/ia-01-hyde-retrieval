from ia_core import HashingEmbedder, VectorStore, StubLLM, load_corpus
from ia01_hyde import NaiveRetriever, HydeRetriever


def _ids(r):
    return [p.id for p, _ in r]


def _store():
    return VectorStore(HashingEmbedder(dim=512)).index(load_corpus())


def test_naive_finds_relevant():
    assert "aje-2" in _ids(NaiveRetriever(_store()).retrieve("reintenta un job fallido con backoff", 3))


def test_hyde_returns_k():
    res = HydeRetriever(_store(), StubLLM(), n=1).retrieve("reintenta un job fallido con backoff", 3)
    assert len(res) == 3 and "aje-2" in _ids(res)


def test_hyde_fallback_on_llm_failure():
    class Boom:
        def complete(self, p, **k):
            raise RuntimeError("caido")
    assert len(HydeRetriever(_store(), Boom()).retrieve("x", 3)) == 3
