"""Select verbatim excerpts for generation, keeping the original evidence for verification."""
import json

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model
from rag.evidence import Evidence, check_quote, collect_evidence, evidence_json
from schema.schema import RefinedBulletsResponse
from utils.logger_handler import logger
from utils.prompt_loader import load_knowledge_refinement_prompt
from utils.structured_call import invoke_structured_with_retry


def refine_evidence(query: str, evidence: list[Evidence], model) -> str:
    if not evidence:
        return ""
    original = evidence_json(evidence)
    by_id = {item["evidence_id"]: item for item in evidence}
    try:
        response = invoke_structured_with_retry(
            prompt=PromptTemplate.from_template(load_knowledge_refinement_prompt()),
            model=model, schema=RefinedBulletsResponse,
            inputs={"query": query, "context": original},
        )
        excerpts = {}
        for ref in response.bullets:
            check_quote(ref, by_id)
            excerpts[(ref.evidence_id, ref.quote)] = ref.model_dump()
        if excerpts:
            return json.dumps(list(excerpts.values()), ensure_ascii=False)
    except Exception as exc:
        logger.warning("Refinement failed (%s), using original evidence", type(exc).__name__)
    return original


def refine_documents(query: str, docs: list[Document], model=None) -> str:
    return refine_evidence(query, collect_evidence(docs), model if model is not None else chat_model)

