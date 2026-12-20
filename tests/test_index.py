"""Exercise real persistent Chroma in a child so Windows releases its file handles."""
import os
from pathlib import Path
import subprocess
import sys


def _sync_test(root):
    from langchain_core.embeddings import Embeddings
    from rag.vector_store import VectorStoreService
    from utils.config_handler import chroma_conf, rag_conf

    class FakeEmbeddings(Embeddings):
        writes = 0
        fail = False

        def embed_documents(self, texts):
            if self.fail:
                raise RuntimeError("simulated embedding failure")
            self.writes += len(texts)
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    data = root / "data"
    data.mkdir()
    config = dict(chroma_conf, data_path=str(data), persist_directory=str(root / "index"))
    model = dict(rag_conf, embedding_dimension=2)
    encoder = FakeEmbeddings()
    source = data / "demo.txt"
    source.write_text("old", encoding="utf-8")
    index = VectorStoreService(config, encoder, model)
    assert index.load_document() == 1 and encoder.writes == 1
    original = index.vector_store.get()
    assert original["documents"] == ["old"]
    index.vector_store.delete(ids=original["ids"])
    assert index.load_document() == 1 and encoder.writes == 2
    assert index.vector_store.get()["ids"] == original["ids"]

    source.write_text("new", encoding="utf-8")
    encoder.fail = True
    try:
        index.load_document()
    except RuntimeError as error:
        assert "simulated" in str(error)
    else:
        raise AssertionError("Write failures must be visible")
    assert index.vector_store.get()["documents"] == ["old"]
    encoder.fail = False
    assert index.load_document() == 1
    assert index.vector_store.get()["documents"] == ["new"]

    # Either a model or splitting change must select a different collection.
    VectorStoreService(config, encoder, dict(model, embedding_revision="changed"))
    VectorStoreService(dict(config, chunk_overlap=12), encoder, model)
    assert encoder.writes == 5
    source.unlink()
    assert index.load_document() == 0
    assert index.vector_store.get()["ids"] == []


def test_persistent_index(tmp_path):
    env = dict(os.environ, ANONYMIZED_TELEMETRY="False", RAG_CHAT_PROVIDER="codex")
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['_sync_test'](pathlib.Path(sys.argv[2]))",
         str(Path(__file__).resolve()), str(tmp_path)],
        env=env, cwd=Path(__file__).resolve().parents[1], check=True, timeout=90,
    )
