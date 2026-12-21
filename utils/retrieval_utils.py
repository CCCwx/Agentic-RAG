"""
Multi-query retrieval and deduplication for Stage 2.
Merge unique candidates before global reranking.
"""
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from rag.pdf_refs import requested_refs
from rag.visual_index import VisualIndex
from utils.logger_handler import logger


def _doc_key(doc: Document) -> str:
    """Key for deduplication: content + source if present."""
    meta = doc.metadata or {}
    source = meta.get("source", "")
    if "content_type" in meta:
        return str((source, meta.get("page"), meta.get("chunk_index"), meta["content_type"], doc.page_content))
    return (doc.page_content or "").strip() + "|" + str(source)


def multi_query_retrieve(
    vector_store: VectorStore,
    query_list: list[str],
    k_per_query: int = 2,
    *,
    visual_index: VisualIndex | None = None,
) -> list[Document]:
    """Keep the first copy of each candidate across successful query variants."""
    if k_per_query < 1:
        raise ValueError("k_per_query must be positive")
    seen_keys = set()
    merged: list[Document] = []
    retriever = vector_store.as_retriever(search_kwargs={"k": k_per_query})

    queries = dict.fromkeys(q.strip() for q in query_list if q and q.strip())
    refs = requested_refs(next(iter(queries), ""))
    failures = 0
    for n, q in enumerate(queries):
        try:
            docs = retriever.invoke(q)
        except Exception as e:
            failures += 1
            logger.warning("Local retrieval failed (%s)", type(e).__name__)
            continue
        # Only explicit references in the original question constrain the extra search.
        if n == 0:
            for key in sorted(refs)[:3]:
                try:
                    matches = vector_store.similarity_search(q, k=max(8, k_per_query), filter={"locator": key})
                    docs = [*docs, *matches]
                except Exception as exc:
                    logger.warning("PDF reference search unavailable (%s)", type(exc).__name__)
        if not refs and any(d.metadata.get("content_type") in {"figure", "image", "table", "ocr"} for d in docs):
            # New layout records compete with the original prose for the same top-k.
            # Keep their candidates and restore the text budget before reranking.
            try:
                deeper = vector_store.similarity_search(q, k=4 * k_per_query)
                prose = [d for d in deeper if d.metadata.get("content_type", "text") == "text"]
                docs = [*docs, *prose[:k_per_query]]
            except Exception as exc:
                logger.warning("Extra PDF text retrieval unavailable (%s)", type(exc).__name__)
        for doc in docs:
            if not doc.page_content.strip():
                continue
            key = _doc_key(doc)
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(doc)
    if queries and visual_index is not None:
        try:
            # The standalone question anchors both channels. An LLM rewrite cannot steer
            # the page search away from the original question.
            hits = visual_index.search(next(iter(queries)), k_per_query)
        except Exception as exc:
            if not merged:
                raise RuntimeError("视觉检索失败，且没有可用的文本候选。") from exc
            logger.warning("Visual retrieval unavailable (%s). Using text only.", type(exc).__name__)
            hits = []
        positions = {doc.id: i for i, doc in enumerate(merged) if doc.id}
        for rank, hit in enumerate(hits, 1):
            for doc in hit.documents:
                # Keep the original Chroma ID and provenance. Scores belong to this query only.
                meta = dict(doc.metadata, visual_rank=rank, visual_score=hit.score,
                            visual_only=doc.id not in positions)
                candidate = doc.model_copy(update={"metadata": meta})
                if doc.id in positions:
                    merged[positions[doc.id]] = candidate
                else:
                    positions[doc.id] = len(merged)
                    merged.append(candidate)
    if failures and not merged:
        raise RuntimeError("本地检索服务异常，无法判断知识库是否有相关资料。")
    return merged
