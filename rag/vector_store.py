"""Build and reconcile the local Chroma index against the source documents."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import chat_model, embed_model, provider_identity, vision_model_for
from rag.pdf_ingestion import pdf_chunks
from rag.visual_index import create_visual_index
from rag.vision import read_asset, vision_mode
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
        self.vision_mode = vision_mode(self.config)
        self.visual_index = create_visual_index(self.config, self.vision_mode, self.root)
        split = {k: self.config[k] for k in ("chunk_size", "chunk_overlap", "separators")}
        self.splitter = RecursiveCharacterTextSplitter(**split)
        signature = {
            "version": 2, "pdf_vision": self.vision_mode, **split,
            **{k: v for k, v in model.items() if k.startswith("embedding_")},
        }
        if self.vision_mode == "ocr":
            from rag.ocr import ocr_identity
            signature["ocr"] = ocr_identity()
        version = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
        name = f"{self.config['collection_name']}-{version}"
        self.pdf_cache = self.root / "pdf-layout" / version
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

    def _pdf_documents(self, path: Path, source: str) -> list[Document]:
        """Reuse unchanged layouts across restarts. Check that cached images are intact."""
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        provider = provider_identity(vision_model_for(chat_model)) if self.vision_mode == "index" else None
        digest.update(json.dumps([source, provider]).encode())
        cache = self.pdf_cache / (digest.hexdigest() + ".json")
        if cache.is_file():
            try:
                rows = json.loads(cache.read_text(encoding="utf-8"))
                docs = [Document(page_content=row["text"], metadata=row["metadata"]) for row in rows]
                for image_id in {d.metadata.get("image_id") for d in docs} - {None, ""}:
                    read_asset(image_id)
                return docs
            except (ValueError, KeyError, OSError, TypeError):
                pass
        docs = pdf_chunks(path, self.splitter, self.config["chunk_size"], self.vision_mode, chat_model)
        rows = [{"text": d.page_content, "metadata": d.metadata} for d in docs]
        self.pdf_cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=self.pdf_cache, delete=False, encoding="utf-8") as tmp:
            json.dump(rows, tmp, ensure_ascii=False)
        Path(tmp.name).replace(cache)
        return docs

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
                docs = self._pdf_documents(path, source)
            elif suffix == ".txt":
                docs = self.splitter.split_documents([Document(page_content=path.read_text(encoding="utf-8"))])
            else:
                raise ValueError(f"Unsupported document type: {suffix}")
            for i, doc in enumerate(docs):
                doc.metadata["source"] = source
                doc.metadata["chunk_index"] = i
                key = [source, doc.metadata.get("page"), i, doc.page_content]
                if "content_type" in doc.metadata:
                    key.append(doc.metadata)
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
            if self.visual_index is not None:
                self.visual_index.sync(desired)
            return len(desired)


if __name__ == "__main__":
    service = VectorStoreService()
    print(f"Index ready: {len(service.vector_store.get(include=[])['ids'])} chunks in {service.root}")
    if service.visual_index is not None:
        print(f"Visual index ready: {len(service.visual_index.pages)} distinct page images")


