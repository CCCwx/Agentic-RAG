"""Exact late-interaction search over the current set of rendered PDF pages."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

from langchain_core.documents import Document
import numpy as np

from model.colpali import ColPaliEncoder
from model.siglip import SiglipEncoder
from rag.vision import read_asset, write_cache


@dataclass(frozen=True)
class PageHit:
    score: float
    documents: tuple[Document, ...]


def maxsim(query: np.ndarray, page: np.ndarray) -> float:
    """Sum the best patch similarity for each token. This is not a probability."""
    scores = np.einsum("td,pd->tp", query, page, dtype=np.float32, casting="same_kind")
    return float(scores.max(axis=1).sum())


def create_visual_index(config, mode, root):
    selected = os.getenv("RAG_VISUAL_RETRIEVER", config.get("visual_retriever", "disabled")).strip().lower()
    if selected not in {"disabled", "siglip2", "colpali"}:
        raise ValueError("RAG_VISUAL_RETRIEVER must be disabled, siglip2 or colpali")
    if selected == "disabled" or mode == "disabled":
        return None
    return VisualIndex(root, SiglipEncoder() if selected == "siglip2" else ColPaliEncoder())


class VisualIndex:
    """Keep one FP16 matrix per distinct PNG. Rebuild membership from live Chroma chunks."""

    def __init__(self, root: Path, encoder):
        self.encoder = encoder
        version = f"1:{encoder.name}:{encoder.revision}:{encoder.dimension}"
        self.directory = root / "visual" / sha256(version.encode()).hexdigest()[:16]
        self.pages: dict[str, tuple[Document, ...]] = {}

    def _matrix(self, image_id: str) -> np.ndarray:
        # The cache path never contains a document name or a user-provided path.
        path = self.directory / (sha256(image_id.encode()).hexdigest() + ".npy")
        if path.exists():
            try:
                data = np.load(path, allow_pickle=False)
                if data.dtype == np.float16 and self._valid(data):
                    return data
            except (OSError, ValueError, EOFError):
                pass
        data = self.encoder.encode_page(read_asset(image_id)).astype(np.float16)
        if not self._valid(data):
            raise ValueError("Invalid visual page embeddings")
        buf = BytesIO()
        np.save(buf, data, allow_pickle=False)
        write_cache(path, buf.getvalue())
        return data

    def _valid(self, vectors):
        return (vectors.ndim == 2 and vectors.shape[0] > 0 and
                vectors.shape[1] == self.encoder.dimension and np.isfinite(vectors).all())

    def sync(self, chunks: dict[str, Document]):
        grouped = {}
        for chunk_id, doc in chunks.items():
            image_id = doc.metadata.get("image_id")
            if image_id and doc.metadata.get("content_type") in {"image", "figure", "table", "ocr"}:
                grouped.setdefault(image_id, []).append(doc.model_copy(update={"id": chunk_id}))
        for image_id in grouped:
            self._matrix(image_id)
        # Publish only a complete snapshot. Removed documents never enter future searches.
        self.pages = {image_id: tuple(docs) for image_id, docs in grouped.items()}

    def search(self, query: str, k: int) -> list[PageHit]:
        pages = self.pages
        if not pages or not query.strip() or k < 1:
            return []
        tokens = self.encoder.encode_query(query)
        if not self._valid(tokens):
            raise ValueError("Invalid visual query embeddings")
        hits = [PageHit(maxsim(tokens, self._matrix(key)), docs) for key, docs in pages.items()]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]
