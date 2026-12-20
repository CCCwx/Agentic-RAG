"""Score each local candidate once per distinct query, then select the evidence."""
from dataclasses import dataclass
from math import isfinite
import re
from statistics import fmean
from typing import Literal, TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, model_validator

from utils.config_handler import rag_conf
from utils.reranker import RerankerService


class RetrievalPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    keep_top_k: int = Field(gt=0)
    min_relevance: float = Field(ge=0, le=1)
    correct_threshold: float = Field(ge=0, le=1)
    expansion_weight: float = Field(ge=0, le=0.5)

    @model_validator(mode="after")
    def check_thresholds(self):
        if self.min_relevance >= self.correct_threshold:
            raise ValueError("min_relevance must be below correct_threshold")
        return self


POLICY = RetrievalPolicy(**rag_conf["retrieval"])
Decision = Literal["Correct", "Ambiguous", "Incorrect"]


class DocumentScore(TypedDict):
    candidate_index: int
    document_id: str | None
    source: str
    chunk_index: int | None
    primary_score: float
    expansion_score: float | None
    score: float
    identifier_conflict: bool
    selected: bool


@dataclass(frozen=True)
class RetrievalResult:
    documents: list[Document]
    ranking: list[DocumentScore]
    score: float
    decision: Decision


def _identifiers(text: str) -> dict[str, set[str]]:
    """Group explicit version/model codes such as v4.2 or X12 by letter prefix."""
    groups: dict[str, set[str]] = {}
    for prefix, number in re.findall(
        r"(?<![a-z0-9])([a-z]+)-?(\d+(?:\.\d+)*)(?![a-z0-9])", text.lower()
    ):
        groups.setdefault(prefix, set()).add(number)
    return groups


def evaluate_documents(
    docs: list[Document],
    queries: list[str],
    reranker: RerankerService,
    policy: RetrievalPolicy = POLICY,
) -> RetrievalResult:
    if not docs:
        return RetrievalResult([], [], 0.0, "Incorrect")
    if not queries or not queries[0].strip():
        raise ValueError("Missing standalone query")
    primary = queries[0].strip()
    expansion = next((q.strip() for q in queries[1:] if q.strip() and q.strip() != primary), None)
    variants = [primary, expansion] if expansion else [primary]
    pairs = [(q, doc.page_content) for q in variants for doc in docs]
    scores = reranker.compute_scores(pairs)
    if len(scores) != len(pairs) or any(not isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid relevance scores from reranker")

    ranking: list[DocumentScore] = []
    requested = _identifiers(primary)
    for i, doc in enumerate(docs):
        base = scores[i]
        extra = scores[len(docs) + i] if expansion else None
        # A weaker rewrite must not penalize a precise match to the user's question.
        boost = policy.expansion_weight * max(0.0, extra - base) if extra is not None else 0.0
        # A chunk without a code can still belong to a relevant manual.
        codes = _identifiers(doc.page_content) if requested else {}
        conflict = any(requested[key].isdisjoint(codes[key]) for key in requested.keys() & codes.keys())
        ranking.append({
            "candidate_index": i, "document_id": doc.id,
            "source": str(doc.metadata.get("source", "")),
            "chunk_index": doc.metadata.get("chunk_index"),
            "primary_score": base, "expansion_score": extra,
            "score": base + boost, "identifier_conflict": conflict, "selected": False,
        })

    # Stable sort preserves retrieval order for exact ties.
    ranking.sort(key=lambda row: (row["score"], row["primary_score"]), reverse=True)
    retained = [
        row for row in ranking
        if not row["identifier_conflict"] and row["score"] >= policy.min_relevance
    ][:policy.keep_top_k]
    if not retained:
        return RetrievalResult([], ranking, 0.0, "Incorrect")
    for row in retained:
        row["selected"] = True
    confidence = fmean(row["score"] for row in retained)
    strong_match = any(row["primary_score"] >= policy.correct_threshold for row in retained)
    decision = "Correct" if strong_match and confidence >= policy.correct_threshold else "Ambiguous"
    return RetrievalResult(
        [docs[row["candidate_index"]] for row in retained], ranking, confidence, decision,
    )
