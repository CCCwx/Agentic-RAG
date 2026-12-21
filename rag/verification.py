"""Draft atomic statements and check each one against raw evidence."""
import json
import re

from langchain_core.prompts import PromptTemplate

from model.factory import vision_model_for
from rag.evidence import Evidence, check_quote, evidence_json
from rag.pdf_refs import REFERENCE, reference_key
from rag.vision import ImageModel, image_requests_enabled, read_asset, read_note
from schema.schema import GroundedDraft, VerificationResponse
from utils.prompt_loader import load_grounded_draft_prompt, load_verification_prompt
from utils.structured_call import invoke_structured_with_retry


def generate_claims(query, standalone_query, history, context, feedback, model) -> list[str]:
    draft = invoke_structured_with_retry(
        prompt=PromptTemplate.from_template(load_grounded_draft_prompt()),
        model=model, schema=GroundedDraft,
        inputs={
            "query": query, "standalone_query": standalone_query,
            "chat_history": history, "context": context,
            "feedback": json.dumps(feedback, ensure_ascii=False),
        },
    )
    return list(dict.fromkeys(draft.claims))


def _numbers(text: str) -> set[str]:
    # A locator in a caption must not double as evidence for a measurement.
    return set(re.findall(r"\d+(?:\.\d+)*", REFERENCE.sub(" ", text)))


def verify_claims(
    query: str, claims: list[str], evidence: list[Evidence], model,
) -> tuple[list[dict], str]:
    if not claims or not evidence:
        raise ValueError("Cannot verify without claims and evidence")
    by_id = {item["evidence_id"]: item for item in evidence}
    numbered = [{"claim_id": i, "claim": claim} for i, claim in enumerate(claims, 1)]
    visuals = [e for e in evidence if e["content_type"] == "visual"]
    if visuals:
        if not image_requests_enabled():
            raise ValueError("Image verification is disabled by RAG_PDF_VISION")
        for e in visuals:
            if e["text"] != read_note(e["observation_id"], e["image_id"]):
                raise ValueError("Image observation changed before verification")
        model = ImageModel(vision_model_for(model), [read_asset(e["image_id"]) for e in visuals])

    def validate(report: VerificationResponse) -> None:
        if sorted(row.claim_id for row in report.checks) != list(range(1, len(claims) + 1)):
            raise ValueError("Expected exactly one verdict per claim")
        for row in report.checks:
            if row.verdict != "NOT_ENOUGH_INFO" and not row.evidence:
                raise ValueError("A positive or contradictory verdict requires a quotation")
            for ref in row.evidence:
                check_quote(ref, by_id)

    report = invoke_structured_with_retry(
        prompt=PromptTemplate.from_template(load_verification_prompt()),
        model=model, schema=VerificationResponse, validate=validate,
        inputs={"query": query, "claims": json.dumps(numbered, ensure_ascii=False),
                "evidence": evidence_json(evidence)},
    )
    results = []
    for row in sorted(report.checks, key=lambda item: item.claim_id):
        claim = claims[row.claim_id - 1]
        check = {**row.model_dump(), "claim": claim}
        # Do not trust a positive label if the supporting excerpts omit a stated number.
        quoted = " ".join(ref.quote for ref in row.evidence)
        cited = [by_id[ref.evidence_id] for ref in row.evidence]
        locators = {reference_key(m) for e in cited for m in REFERENCE.finditer(e["text"])}
        locators.update(e["locator"] for e in cited)
        labels = {reference_key(m) for m in REFERENCE.finditer(claim)}
        if row.verdict == "SUPPORTED" and not labels <= locators:
            check.update(verdict="NOT_ENOUGH_INFO", reason="引用资料的图号或表号与陈述不一致。")
        elif row.verdict == "SUPPORTED" and not _numbers(claim) <= _numbers(quoted):
            absent = ", ".join(sorted(_numbers(claim) - _numbers(quoted)))
            check.update(verdict="NOT_ENOUGH_INFO", reason=f"引文中缺少数字 {absent}。请省略无关数字，并保留原文的准确读数。")
        results.append(check)
    return results, report.missing_query
