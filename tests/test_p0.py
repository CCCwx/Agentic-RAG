"""Offline regression tests for the graph and storage fixes."""
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from agent import corrective_graph as graph
from model.codex_cli import CodexChat
from schema.schema import RefinedBulletsResponse
from utils import knowledge_refinement, postgres_memory
from utils.prompt_loader import load_knowledge_refinement_prompt


def test_refinement_template_and_real_parser():
    prompt = PromptTemplate.from_template(load_knowledge_refinement_prompt())
    assert set(prompt.input_variables) == {"context", "query"}
    model = Mock()
    model.with_structured_output.return_value = RunnableLambda(
        lambda value: RefinedBulletsResponse(bullets=["fact", "- fact"])
    )
    assert knowledge_refinement.refine_documents(
        "query", [Document(page_content="source")], model
    ) == "- fact"
    model.with_structured_output.assert_called_once_with(RefinedBulletsResponse)


def test_refinement_failure_uses_source():
    model = Mock()
    model.with_structured_output.side_effect = ValueError("bad output")
    result = knowledge_refinement.refine_documents(
        "query", [Document(page_content="original evidence")], model
    )
    assert "original evidence" in result


@pytest.fixture
def services(monkeypatch):
    calls = Mock()
    calls.retrieve.return_value = [Document(page_content="source evidence")]
    calls.reranker.crag_max_score.return_value = 0.95
    calls.reranker.support_scores.return_value = [0.9]
    calls.web.return_value = []
    calls.generate.return_value = "draft"
    calls.judge.return_value = "Useful"
    calls.intent.return_value = "Retrieval Needed"

    def complete(prompt, schema=None):
        if schema is None:
            return calls.generate()
        if schema is graph.IntentResponse:
            return schema(response=calls.intent()).model_dump_json()
        if schema is graph.ExpandedQueriesResponse:
            return schema(queries=["query"]).model_dump_json()
        if schema is graph.UtilityResponse:
            return schema(response=calls.judge()).model_dump_json()
        assert schema is RefinedBulletsResponse
        return schema(bullets=["summary"]).model_dump_json()

    model = CodexChat()
    monkeypatch.setattr(model, "_complete", complete)
    monkeypatch.setattr(graph, "chat_model", model)
    monkeypatch.setattr(knowledge_refinement, "chat_model", model)
    monkeypatch.setattr(graph, "_get_vector_store", lambda: Mock())
    monkeypatch.setattr(graph, "multi_query_retrieve", calls.retrieve)
    monkeypatch.setattr(graph, "_get_reranker", lambda: calls.reranker)
    monkeypatch.setattr(graph, "web_search", calls.web)
    return calls


@pytest.mark.parametrize("stream", [True, False])
def test_unsupported_answer_never_escapes(services, stream):
    services.reranker.support_scores.return_value = [0.0]
    if stream:
        result = "".join(graph.run_rag_stream("query"))
    else:
        result = graph.run_rag("query")
    assert graph.INSUFFICIENT_EVIDENCE in result
    assert "draft" not in result
    assert services.generate.call_count == graph.MAX_HALLUCI_GENERATE + 1
    assert services.reranker.support_scores.call_count == services.generate.call_count
    services.judge.assert_not_called()


def test_success_after_retry_checks_raw_documents(services):
    services.reranker.support_scores.side_effect = [[0.0], [0.95]]
    assert graph.run_rag("query") == "draft"
    services.reranker.support_scores.assert_called_with("draft", ["source evidence"])
    services.judge.assert_called_once()


def test_missing_evidence_ends_without_generation(services):
    services.retrieve.return_value = []
    assert graph.run_rag("query") == graph.INSUFFICIENT_EVIDENCE
    services.web.assert_called_once_with(["query"])
    services.generate.assert_not_called()
    services.judge.assert_not_called()


def test_history_only_does_not_escalate_to_web(services):
    services.intent.return_value = "No Retrieval"
    services.judge.return_value = "Not Useful"
    assert graph.run_rag("query") == graph.UNRESOLVED
    services.web.assert_not_called()
    services.retrieve.assert_not_called()


def test_retry_uses_structured_query_and_checks_new_answer(services, monkeypatch):
    services.judge.side_effect = ["Not Useful", "Useful"]
    services.generate.side_effect = ["rejected draft", "new answer"]
    monkeypatch.setattr(graph, "query_similarity", lambda *_: 1.0)
    services.web.return_value = [Document(page_content="supplementary evidence")]
    assert graph.run_rag("query") == "new answer"
    services.web.assert_called_once_with(["query"])
    services.reranker.support_scores.assert_called_with(
        "new answer", ["source evidence", "supplementary evidence"]
    )


def test_ambiguous_evidence_survives_web_outage(services):
    services.reranker.crag_max_score.return_value = 0.5
    assert graph.run_rag("query") == "draft"
    services.web.assert_called_once()
    services.reranker.support_scores.assert_called_once_with("draft", ["source evidence"])


@pytest.mark.parametrize("raw,expected", [
    ("Not Useful", "Not Useful"), ("Useful ", "Useful"),
    ('{"response":"Not Useful"}', "Not Useful"), ("Maybe Useful", "Not Useful"),
    ('{"response":"Useful"}', "Useful"),
])
def test_utility_fallback_exact_match(services, raw, expected):
    services.judge.side_effect = ValueError("malformed structured output")
    services.generate.return_value = raw
    state = dict(graph._initial_state("query"), answer="draft",
                 overall_generate_counter=graph.MAX_OVERALL_GENERATE)
    result = graph.stage5_utility_check(state)
    assert result["utility"] == expected
    assert (result["final_answer"] == "draft") == (expected == "Useful")


def test_recent_messages_with_tied_timestamps(monkeypatch):
    # Execute the application's SELECT against an in-memory table using DB-API placeholders.
    class Connection:
        def __init__(self):
            self.db = sqlite3.connect(":memory:")
            self.db.execute("CREATE TABLE conversation_memory (id, thread_id, role, content, created_at)")
            self.db.executemany("INSERT INTO conversation_memory VALUES (?, 't', 'user', ?, ?)",
                                [(i, str(i), i // 3) for i in range(1, 61)])
            self.db.execute("INSERT INTO conversation_memory VALUES (61, 'other', 'user', 'x', 99)")

        def cursor(self):
            return closing(self)

        def execute(self, sql, params):
            self.result = self.db.execute(sql.replace("%s", "?"), params)

        def fetchall(self):
            return self.result.fetchall()

        def close(self):
            self.db.close()

    monkeypatch.setattr(postgres_memory, "_get_connection", Connection)
    rows = postgres_memory.get_recent_messages("t", limit=50)
    assert [row["content"] for row in rows] == [str(i) for i in range(11, 61)]
