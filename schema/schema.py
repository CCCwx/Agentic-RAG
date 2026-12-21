"""
Schema for enforcing structured agent / LLM outputs in the RAG workflow.
"""
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import List, Literal


# --- Stage 1: Intent routing ---
class IntentResponse(BaseModel):
    """Intent classification: No Retrieval | Retrieval Needed."""
    response: Literal["No Retrieval", "Retrieval Needed"] = Field(
        ...,
        description="One of: 'No Retrieval' or 'Retrieval Needed'."
    )


class StandaloneQueryResponse(BaseModel):
    """Resolve the subject of a follow-up without answering the question."""
    query: str = Field(min_length=1)


# --- Stage 1: Query expansion ---
class ExpandedQueriesResponse(BaseModel):
    """1-2 rewritten/expanded search queries."""
    queries: List[str] = Field(
        ...,
        min_length=1,
        max_length=2,
        description="List of 1 or 2 query strings for retrieval."
    )


# --- Stage 5: Utility check ---
class UtilityResponse(BaseModel):
    """Whether the answer is useful for the user's question."""
    response: Literal["Useful", "Not Useful"] = Field(
        ...,
        description="One of: 'Useful' or 'Not Useful'."
    )


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class EvidenceQuote(EvidenceModel):
    evidence_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=500)


class PageObservation(EvidenceModel):
    """An interpretation of the pixels, distinct from verbatim PDF text."""
    description: str = Field(max_length=2400)


class RefinedBulletsResponse(EvidenceModel):
    """Extractive notes tied to the original chunks."""
    bullets: list[EvidenceQuote]


class GroundedDraft(EvidenceModel):
    """Only these exact statements may later be shown to the user."""
    claims: list[str] = Field(max_length=20)

    @field_validator("claims")
    @classmethod
    def validate_claims(cls, claims):
        if any(not claim or len(claim.splitlines()) != 1 or "【" in claim or "】" in claim for claim in claims):
            raise ValueError("Use one non-empty statement per item, without citation markers")
        return claims


class ClaimCheck(EvidenceModel):
    claim_id: int = Field(ge=1)
    verdict: Literal["SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_INFO"]
    evidence: list[EvidenceQuote]
    reason: str = Field(min_length=1, max_length=400)


class VerificationResponse(EvidenceModel):
    checks: list[ClaimCheck] = Field(min_length=1)
    missing_query: str


