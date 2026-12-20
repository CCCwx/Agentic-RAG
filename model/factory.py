"""Select the chat provider independently of the local retrieval models."""
import os
from functools import cached_property

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

from model.codex_cli import CodexChat
from model.weights import model_path
from utils.config_handler import rag_conf

load_dotenv()


def create_chat_model():
    provider = os.getenv("RAG_CHAT_PROVIDER", rag_conf["chat_provider"]).strip().lower()
    if provider == "codex":
        return CodexChat(
            model=os.getenv("RAG_CODEX_MODEL", rag_conf["codex_model"]),
            timeout=rag_conf["codex_timeout_seconds"],
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=rag_conf["chat_model_name"])
    raise ValueError(f"Unknown RAG_CHAT_PROVIDER: {provider}")


class LocalEmbeddings(Embeddings):
    """Use the same pinned encoder for indexing, queries and rewrite comparisons."""

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(
            model_path(rag_conf["embedding_model_name"], rag_conf["embedding_revision"]),
            trust_remote_code=False,
        )
        if model.get_sentence_embedding_dimension() != rag_conf["embedding_dimension"]:
            raise ValueError("Embedding dimension does not match config/rag.yml")
        return model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([rag_conf["embedding_query_prefix"] + text])[0]


chat_model = create_chat_model()
embed_model = LocalEmbeddings()
