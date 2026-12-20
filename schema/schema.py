"""
Schema for enforcing structured agent / LLM outputs in the RAG workflow.
"""
from pydantic import BaseModel, Field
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

# --- Knowledge refinement (bullets) ---
class RefinedBulletsResponse(BaseModel):
    """Refined bullet points extracted from documents."""
    bullets: List[str] = Field(
        ...,
        min_length=1,
        description="List of concise bullet point strings.",
    )


