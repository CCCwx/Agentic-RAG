"""Prepare search text without changing the user's original message."""
from langchain_core.prompts import PromptTemplate

from schema.schema import ExpandedQueriesResponse, StandaloneQueryResponse
from utils.prompt_loader import load_contextualize_prompt, load_query_expansion_prompt
from utils.structured_call import invoke_structured_with_retry


def contextualize(query: str, history: str, model) -> str:
    if not history.strip() or history.strip() in {"(No chat history.)", "(无)"}:
        return query
    result = invoke_structured_with_retry(
        prompt=PromptTemplate.from_template(load_contextualize_prompt()),
        model=model,
        schema=StandaloneQueryResponse,
        inputs={"query": query, "chat_history": history},
        fallback=lambda: StandaloneQueryResponse(query=query),
    )
    return result.query.strip() or query


def search_queries(standalone: str, model) -> list[str]:
    """Use at most one distinct expansion on the initial and retry paths."""
    result = invoke_structured_with_retry(
        prompt=PromptTemplate.from_template(load_query_expansion_prompt()),
        model=model,
        schema=ExpandedQueriesResponse,
        inputs={"query": standalone},
        fallback=lambda: ExpandedQueriesResponse(queries=[standalone]),
    )
    for item in result.queries:
        rewrite = item.strip()
        if rewrite and rewrite != standalone:
            return [standalone, rewrite]
    return [standalone]
