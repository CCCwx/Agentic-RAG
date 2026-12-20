"""
Multi-query retrieval and deduplication for Stage 2.
Merge unique candidates before global reranking.
"""
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from utils.logger_handler import logger


def _doc_key(doc: Document) -> str:
    """Key for deduplication: content + source if present."""
    meta = doc.metadata or {}
    source = meta.get("source", "")
    return (doc.page_content or "").strip() + "|" + str(source)


def multi_query_retrieve(
    vector_store: VectorStore,
    query_list: list[str],
    k_per_query: int = 2,
) -> list[Document]:
    """Keep the first copy of each candidate across successful query variants."""
    if k_per_query < 1:
        raise ValueError("k_per_query must be positive")
    seen_keys = set()
    merged: list[Document] = []
    retriever = vector_store.as_retriever(search_kwargs={"k": k_per_query})

    queries = dict.fromkeys(q.strip() for q in query_list if q and q.strip())
    failures = 0
    for q in queries:
        try:
            docs = retriever.invoke(q)
        except Exception as e:
            failures += 1
            logger.warning("Local retrieval failed (%s)", type(e).__name__)
            continue
        for doc in docs:
            if not doc.page_content.strip():
                continue
            key = _doc_key(doc)
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(doc)
    if failures and not merged:
        raise RuntimeError("本地检索服务异常，无法判断知识库是否有相关资料。")
    return merged
