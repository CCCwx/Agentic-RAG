"""Offline regression tests for the graph and storage fixes."""
import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from agent import corrective_graph as graph
from model.codex_cli import CodexChat
from schema.schema import (
    ExpandedQueriesResponse, GroundedDraft, RefinedBulletsResponse, StandaloneQueryResponse,
    VerificationResponse,
)
from rag.evidence import collect_evidence
from utils.config_handler import chroma_conf
from utils import knowledge_refinement, postgres_memory
from utils.prompt_loader import load_knowledge_refinement_prompt


def test_refinement_template_and_real_parser():
    prompt = PromptTemplate.from_template(load_knowledge_refinement_prompt())
    assert set(prompt.input_variables) == {"context", "query"}
    docs = [Document(page_content="original fact")]
    eid = collect_evidence(docs)[0]["evidence_id"]
    ref = {"evidence_id": eid, "quote": "fact"}
    model = Mock()
    model.with_structured_output.return_value = RunnableLambda(
        lambda value: RefinedBulletsResponse(bullets=[ref, ref])
    )
    assert json.loads(knowledge_refinement.refine_documents("query", docs, model)) == [ref]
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
    calls.reranker.compute_scores.return_value = [0.95]
    calls.verify.return_value = "SUPPORTED"
    calls.web.return_value = []
    calls.generate.return_value = "draft"
    calls.judge.return_value = "Useful"
    calls.intent.return_value = "Retrieval Needed"
    calls.contextualize.return_value = "standalone"
    calls.expand.return_value = ["query"]

    def complete(prompt, schema=None):
        if schema is None:
            return calls.generate(prompt.to_string())
        if schema is graph.IntentResponse:
            return schema(response=calls.intent()).model_dump_json()
        if schema is StandaloneQueryResponse:
            return schema(query=calls.contextualize(prompt.to_string())).model_dump_json()
        if schema is ExpandedQueriesResponse:
            return schema(queries=calls.expand(prompt.to_string())).model_dump_json()
        if schema is graph.UtilityResponse:
            return schema(response=calls.judge(prompt.to_string())).model_dump_json()
        if schema is GroundedDraft:
            text = calls.generate(prompt.to_string())
            return schema(claims=[text] if isinstance(text, str) else text).model_dump_json()
        if schema is VerificationResponse:
            sources = json.loads(prompt.to_string().split("Original evidence: ")[1].splitlines()[0])
            verdict = calls.verify(sources)
            if isinstance(verdict, dict):
                return json.dumps(verdict)
            source = sources[-1]
            quote = {"evidence_id": source["evidence_id"], "quote": source["text"]}
            return schema(checks=[{
                "claim_id": 1, "verdict": verdict, "evidence": [quote],
                "reason": "specific correction",
            }], missing_query="supplementary search").model_dump_json()
        assert schema is RefinedBulletsResponse
        return schema(bullets=[]).model_dump_json()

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
    services.verify.return_value = "CONTRADICTED"
    if stream:
        result = "".join(graph.run_rag_stream("query"))
    else:
        result = graph.run_rag("query")
    assert graph.INSUFFICIENT_EVIDENCE in result
    assert "draft" not in result
    assert services.generate.call_count == graph.MAX_VERIFICATION_RETRIES + 1
    assert services.verify.call_count == services.generate.call_count
    assert "specific correction" in services.generate.call_args.args[0]
    assert services.retrieve.call_count == 1
    services.judge.assert_not_called()


def test_success_after_retry_checks_raw_documents(services):
    services.generate.side_effect = ["wrong answer", "corrected"]
    services.verify.side_effect = ["CONTRADICTED", "SUPPORTED"]
    result = graph.run_rag("query")
    assert result.startswith("corrected【1】") and "wrong answer" not in result
    assert services.verify.call_args.args[0][0]["text"] == "source evidence"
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
    assert graph.run_rag("query", chat_history=[{"role": "user", "content": "history"}]) == graph.UNRESOLVED
    services.contextualize.assert_not_called()
    services.expand.assert_not_called()
    services.verify.assert_not_called()
    services.web.assert_not_called()
    services.retrieve.assert_not_called()


def test_ambiguous_intent_cannot_skip_verification(services):
    services.intent.side_effect = ValueError("malformed routing")
    services.generate.side_effect = ["Retrieval Needed, not No Retrieval", "answer"]
    assert graph.run_rag("query").startswith("answer【1】")
    services.verify.assert_called_once()


def test_failed_supplement_never_exposes_unsupported_details(services):
    services.retrieve.side_effect = [[Document(page_content="source")], RuntimeError("unavailable")]
    services.verify.return_value = "NOT_ENOUGH_INFO"
    result = list(graph.run_rag_events("query"))[-1]
    assert result == {"type": "final", "answer": graph.INSUFFICIENT_EVIDENCE,
                      "history_text": graph.INSUFFICIENT_EVIDENCE, "sources": []}
    assert services.retrieve.call_count == 2
    services.web.assert_not_called()
    services.judge.assert_not_called()


def test_followup_uses_standalone_for_search_and_retry_but_keeps_user_question(services, monkeypatch):
    history = graph._format_chat_history([
        {"role": "user", "content": "我问的是 X10"},
        {"role": "assistant", "content": "▶ 检索\n--- 回答 ---\n\n请继续"},
    ])
    services.contextualize.return_value = "X10 保修多久？"
    services.expand.side_effect = [["X10 质保"], ["X10 保修期"]]
    services.reranker.compute_scores.return_value = [0.9, 0.8]
    services.judge.side_effect = ["Not Useful", "Useful"]
    monkeypatch.setattr(graph, "query_similarity", lambda *_: 0.1)
    state = graph.build_rag_graph().invoke(
        graph._initial_state("它保修多久？", history), {"configurable": {"thread_id": "followup"}},
    )
    assert state["query"] == "它保修多久？"
    assert state["standalone_query"] == "X10 保修多久？"
    assert services.contextualize.call_count == 1
    assert "我问的是 X10" in services.contextualize.call_args.args[0]
    assert "▶" not in services.contextualize.call_args.args[0]
    for call in services.expand.call_args_list + services.judge.call_args_list:
        assert state["standalone_query"] in call.args[0]
    for call, rewrite in zip(services.retrieve.call_args_list, ["X10 质保", "X10 保修期"], strict=True):
        assert call.args[1] == [state["standalone_query"], rewrite]
        assert call.kwargs["k_per_query"] == chroma_conf["k"]
    assert state["query"] in services.generate.call_args.args[0]
    assert state["document_scores"][0]["selected"]
    assert state["final_answer"] == "draft【1】"


def test_retry_uses_structured_query_and_checks_new_answer(services, monkeypatch):
    services.judge.side_effect = ["Not Useful", "Useful"]
    services.generate.side_effect = ["rejected draft", "new answer"]
    monkeypatch.setattr(graph, "query_similarity", lambda *_: 1.0)
    services.web.return_value = [Document(page_content="supplementary evidence")]
    result = graph.run_rag("query")
    assert result.startswith("new answer【1】") and "rejected draft" not in result
    services.web.assert_called_once_with(["query"])
    assert [r["text"] for r in services.verify.call_args.args[0]] == ["source evidence", "supplementary evidence"]


def test_ambiguous_evidence_survives_web_outage(services):
    services.reranker.compute_scores.return_value = [0.5]
    assert graph.run_rag("query").startswith("draft【1】")
    services.web.assert_called_once()
    assert services.verify.call_args.args[0][0]["text"] == "source evidence"


def test_mixed_answer_requires_correction_and_never_streams_bad_claim(services):
    services.generate.side_effect = [["first", "wrong detail"], "first"]

    def verify(sources):
        ref = {"evidence_id": sources[0]["evidence_id"], "quote": sources[0]["text"]}
        checks = [{"claim_id": 1, "verdict": "SUPPORTED", "evidence": [ref], "reason": "matches"}]
        if services.verify.call_count == 1:
            checks.append({"claim_id": 2, "verdict": "CONTRADICTED", "evidence": [ref], "reason": "conflict"})
        return {"checks": checks, "missing_query": ""}

    services.verify.side_effect = verify
    events = list(graph.run_rag_events("query"))
    assert all(set(event) == {"type", "label"} for event in events[:-1])
    assert "wrong detail" not in str(events)
    assert events[-1]["history_text"] == "first"
    assert events[-1]["answer"] == "first【1】"
    assert "wrong detail" in services.generate.call_args.args[0]
    assert services.verify.call_count == 2
    services.judge.assert_called_once()


def test_missing_fact_gets_one_local_supplement(services):
    services.verify.side_effect = ["NOT_ENOUGH_INFO", "NOT_ENOUGH_INFO", "SUPPORTED"]
    original = Document(id="existing", page_content="first")
    extra = Document(id="additional", page_content="extra", metadata={"source": "new.txt"})
    services.retrieve.side_effect = [[original], [original, extra]]
    services.reranker.compute_scores.side_effect = [[0.9], [0.94, 0.8]]
    state = graph.build_rag_graph().invoke(
        graph._initial_state("query"), {"configurable": {"thread_id": "missing"}},
    )
    assert state["sources"][0]["source"] == "new.txt"
    assert state["verification_retries"] == 2 and len(state["verification_history"]) == 3
    assert len(state["evidence"]) == 2
    assert services.retrieve.call_count == 2
    assert services.retrieve.call_args.args[1] == ["query", "supplementary search"]
    assert services.reranker.compute_scores.call_args.args[0] == [
        ("query supplementary search", "extra"), ("query", "extra"),
    ]
    services.web.assert_not_called()


def test_corrupt_report_cannot_publish_draft(services):
    services.verify.return_value = {"checks": [], "missing_query": ""}
    result = list(graph.run_rag_events("query"))[-1]
    assert result["answer"] == graph.VERIFICATION_FAILED
    assert result["history_text"] == graph.VERIFICATION_FAILED
    assert not result["sources"]
    services.judge.assert_not_called()


def test_web_only_citation_and_empty_draft(services):
    services.retrieve.return_value = []
    services.web.return_value = [Document(page_content="web original", metadata={
        "title": "Manual", "url": "https://example.org/guide",
    })]
    result = graph.run_rag("query")
    assert "https://example.org/guide" in result and "web original" in result
    services.generate.return_value = []
    assert graph.run_rag("query") == graph.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("raw,expected", [
    ("Not Useful", "Not Useful"), ("Useful ", "Useful"),
    ('{"response":"Not Useful"}', "Not Useful"), ("Maybe Useful", "Not Useful"),
    ('{"response":"Useful"}', "Useful"),
])
def test_utility_fallback_exact_match(services, raw, expected):
    services.judge.side_effect = ValueError("malformed structured output")
    services.generate.return_value = raw
    state = dict(graph._initial_state("query"), answer="draft", intent="No Retrieval",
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
