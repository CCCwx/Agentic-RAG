"""Build and reconcile the local Chroma index against the source documents."""
from hashlib import sha256
import json
from pathlib import Path

from filelock import FileLock
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embed_model
from utils.config_handler import chroma_conf, rag_conf
from utils.path_tool import get_abs_path


class VectorStoreService:
    """One collection per encoder and chunking configuration. Never modify legacy data."""

    def __init__(self, config=None, embeddings=None, model_config=None):
        self.config = config or chroma_conf
        model = model_config or rag_conf
        self.data = Path(get_abs_path(self.config["data_path"]))
        self.root = Path(get_abs_path(self.config["persist_directory"]))
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.root / "sync.lock"))
        self.dimension = model["embedding_dimension"]
        split = {k: self.config[k] for k in ("chunk_size", "chunk_overlap", "separators")}
        self.splitter = RecursiveCharacterTextSplitter(**split)
        signature = {
            "version": 1, **split,
            **{k: v for k, v in model.items() if k.startswith("embedding_")},
        }
        version = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
        name = f"{self.config['collection_name']}-{version}"
        with self.lock:
            self.vector_store = Chroma(
                collection_name=name,
                embedding_function=embeddings if embeddings is not None else embed_model,
                persist_directory=str(self.root),
                collection_metadata={"index_version": version, "dimension": self.dimension},
            )
            self.load_document()

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": self.config["k"]})

    def _chunks(self) -> dict[str, Document]:
        if not self.data.is_dir():
            raise FileNotFoundError(f"Missing knowledge directory: {self.data}")
        allowed = {"." + ext.lower() for ext in self.config["allow_knowledge_file_type"]}
        chunks = {}
        for path in sorted(self.data.rglob("*")):
            suffix = path.suffix.lower()
            if not path.is_file() or path.is_symlink() or suffix not in allowed:
                continue
            source = path.relative_to(self.data).as_posix()
            if suffix == ".pdf":
                from utils.file_handler import pdf_loader
                docs = pdf_loader(str(path))
            elif suffix == ".txt":
                docs = [Document(page_content=path.read_text(encoding="utf-8"))]
            else:
                raise ValueError(f"Unsupported document type: {suffix}")
            for i, doc in enumerate(self.splitter.split_documents(docs)):
                doc.metadata["source"] = source
                doc.metadata["chunk_index"] = i
                key = [source, doc.metadata.get("page"), i, doc.page_content]
                chunk_id = sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
                chunks[chunk_id] = doc
        return chunks

    def _check_dimension(self):
        sample = self.vector_store.get(limit=1, include=["embeddings"])
        if sample["ids"] and len(sample["embeddings"][0]) != self.dimension:
            raise ValueError("Index dimension mismatch. Check the configured encoder and index.")

    def load_document(self) -> int:
        """Reconcile actual IDs. Failed writes can be retried without duplicate chunks."""
        with self.lock:
            self._check_dimension()
            desired = self._chunks()
            stored = set(self.vector_store.get(include=[])["ids"])
            missing = sorted(desired.keys() - stored)
            stale = sorted(stored - desired.keys())
            for start in range(0, len(missing), 128):
                batch = missing[start:start + 128]
                self.vector_store.add_documents([desired[key] for key in batch], ids=batch)
            # Never delete old evidence if embedding or inserting replacement chunks failed.
            if missing:
                self._check_dimension()
                if not desired.keys() <= set(self.vector_store.get(include=[])["ids"]):
                    raise RuntimeError("Incomplete Chroma write. Retry index synchronization.")
            for start in range(0, len(stale), 128):
                self.vector_store.delete(ids=stale[start:start + 128])
            if set(self.vector_store.get(include=[])["ids"]) != desired.keys():
                raise RuntimeError("Chroma index verification failed.")
            return len(desired)


if __name__ == "__main__":
    service = VectorStoreService()
    print(f"Index ready: {len(service.vector_store.get(include=[])['ids'])} chunks in {service.root}")


