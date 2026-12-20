"""Offline checks for query preparation, ranking and evaluation."""
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from evaluation.retrieval import load_dataset, summarize
from model.codex_cli import CodexChat
from rag.crag import POLICY, RetrievalPolicy, evaluate_documents
from rag.query import contextualize, search_queries
from utils.retrieval_utils import multi_query_retrieve


def docs(*texts):
    return [Document(page_content=text, metadata={"source": text}, id=str(i))
            for i, text in enumerate(texts)]


def rank(texts, scores, queries=None, policy=POLICY):
    reranker = Mock()
    reranker.compute_scores.return_value = scores
    return evaluate_documents(docs(*texts), queries or ["question"], reranker, policy)


def test_ambiguous_uses_highest_scoring_evidence():
    result = rank("ABCD", [0.05, 0.10, 0.60, 0.10])
    assert result.decision == "Ambiguous"
    assert [doc.page_content for doc in result.documents] == ["C"]
    assert [row["candidate_index"] for row in result.ranking] == [2, 1, 3, 0]


def test_correct_removes_noise_caps_results_and_preserves_metadata():
    policy = RetrievalPolicy(**{**POLICY.model_dump(), "keep_top_k": 2})
    result = rank("ABCDE", [0.12, 0.05, 0.95, 0.81, 0.78], policy=policy)
    assert result.decision == "Correct"
    assert [doc.metadata["source"] for doc in result.documents] == ["C", "D"]
    assert [row["document_id"] for row in result.ranking if row["selected"]] == ["2", "3"]
    assert result.score == pytest.approx(0.88)


def test_single_batch_alignment_and_expansion_drift():
    reranker = Mock()
    reranker.compute_scores.return_value = [0.0, 0.65, 1.0, 1.0]
    result = evaluate_documents(docs("A", "B"), ["primary", "rewrite"], reranker)
    reranker.compute_scores.assert_called_once_with([
        ("primary", "A"), ("primary", "B"), ("rewrite", "A"), ("rewrite", "B")
    ])
    assert result.ranking[0]["primary_score"] == 0.65
    assert result.ranking[0]["expansion_score"] == 1
    assert result.ranking[0]["score"] > POLICY.correct_threshold
    assert result.decision == "Ambiguous"
    assert len(result.documents) == 1


@pytest.mark.parametrize("scores,decision", [
    ([], "Incorrect"), ([0.29], "Incorrect"), ([0.3], "Ambiguous"),
    ([0.7], "Correct"), ([0.99, 0.31], "Ambiguous"),
])
def test_decision_boundaries_and_aggregate(scores, decision):
    result = rank("AB"[:len(scores)], scores, ["q", "q"])
    assert result.decision == decision


def test_identifier_conflicts_and_multi_version_questions():
    texts = ["X10 v4.2", "X12 v4.2", "X10 v3.0", "generic text"]
    result = rank(texts, [0.8, 0.98, 0.95, 0.72], ["查询x10的V4.2参数"])
    assert [d.page_content for d in result.documents] == ["X10 v4.2", "generic text"]
    assert result.ranking[0]["identifier_conflict"]
    both = rank(texts, [0.8, 0.98, 0.95, 0.1], ["X10 v4.2 和 v3.0"])
    assert [d.page_content for d in both.documents] == ["X10 v3.0", "X10 v4.2"]


@pytest.mark.parametrize("scores", [[], [float("nan")], [1.01]])
def test_bad_reranker_output_is_not_treated_as_empty_search(scores):
    with pytest.raises(ValueError, match="Invalid relevance"):
        rank("A", scores)


def test_invalid_thresholds():
    with pytest.raises(ValidationError):
        RetrievalPolicy(**{**POLICY.model_dump(), "min_relevance": 0.8})


def test_unique_queries_and_candidates():
    store = Mock()
    invoke = store.as_retriever.return_value.invoke
    invoke.side_effect = [docs("a", "b"), docs("b", "c", " ")]
    result = multi_query_retrieve(store, ["a", " a ", " ", "b"], k_per_query=4)
    store.as_retriever.assert_called_once_with(search_kwargs={"k": 4})
    assert invoke.call_count == 2
    assert [item.page_content for item in result] == ["a", "b", "c"]


def test_retrieval_failure_distinct_from_empty_index():
    store = Mock()
    invoke = store.as_retriever.return_value.invoke
    invoke.side_effect = [[], TimeoutError(), TimeoutError(), docs("remaining")]
    assert multi_query_retrieve(store, ["q"]) == []
    with pytest.raises(RuntimeError, match="本地检索"):
        multi_query_retrieve(store, ["q"])
    assert multi_query_retrieve(store, ["q", "rewrite"])[0].page_content == "remaining"


def test_contextualization_skip_and_fallback(monkeypatch):
    model = CodexChat()
    invoke = Mock(side_effect=ValueError("parse"))
    monkeypatch.setattr(model, "_complete", invoke)
    assert contextualize("q", "(No chat history.)", model) == "q"
    invoke.assert_not_called()
    assert contextualize("q", "history", model) == "q"
    assert search_queries("q", model) == ["q"]


def test_benchmark_labels_and_metrics():
    corpus, cases = load_dataset()
    assert corpus and any("history" in c for c in cases)
    assert any(not c["relevant"] for c in cases)
    rows = [
        dict(relevant=["a", "b"], selected=["x", "a"], candidates=["a", "b"],
             decision="Ambiguous", followup=True),
        dict(relevant=[], selected=[], candidates=["x"], decision="Incorrect", followup=False),
    ]
    assert summarize(rows) == {
        "candidate_recall": 1, "recall@2": 0.5, "mrr": 0.5, "context_precision": 0.5,
        "followup_hit@1": 0, "empty_on_unanswerable": 1, "web_routes": 2,
    }
