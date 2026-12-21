"""Select the chat provider independently of the local retrieval models."""
import os
from functools import cached_property

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

from model.codex_cli import CodexChat
from model.weights import model_path
from utils.config_handler import rag_conf

load_dotenv()


def create_chat_model(provider=None, *, vision=False):
    provider = (provider or os.getenv("RAG_CHAT_PROVIDER", rag_conf["chat_provider"])).strip().lower()
    if provider == "codex":
        return CodexChat(
            model=os.getenv("RAG_CODEX_MODEL", rag_conf["codex_model"]),
            timeout=rag_conf["codex_timeout_seconds"],
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=os.getenv("RAG_GEMINI_MODEL", rag_conf["chat_model_name"]))
    if provider in {"openai_compatible", "api"}:
        from model.compatible import CompatibleChat

        base = os.getenv("RAG_API_BASE_URL", "").strip().rstrip("/")
        target = os.getenv("RAG_VISION_API_BASE_URL", "").strip().rstrip("/") if vision else ""
        same_host = not target or target == base

        def setting(name, default=""):
            value = os.getenv("RAG_API_" + name, default) if same_host else default
            return os.getenv("RAG_VISION_API_" + name, value) if vision else value

        return CompatibleChat(
            base_url=target or base,
            model=setting("MODEL"),
            api_key=setting("KEY"),
            output_format=setting("FORMAT", "json_object"),
            timeout=int(setting("TIMEOUT", "120")),
        )
    raise ValueError(f"Unknown RAG_CHAT_PROVIDER: {provider}")


def vision_model_for(chat):
    """Only an explicit override may send images to another provider."""
    provider = os.getenv("RAG_VISION_PROVIDER", "chat").strip().lower()
    if provider in ("chat", ""):
        return chat
    return create_chat_model(provider, vision=True)


def provider_identity(model):
    return [type(model).__name__, str(getattr(model, "model", "")), getattr(model, "cache_key", "")]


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
