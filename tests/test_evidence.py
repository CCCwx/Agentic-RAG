"""Source integrity and fail-closed verification, with no model or network dependency."""
import json
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from agent.agent_tool.web_search import search_documents
from model.codex_cli import CodexChat
from rag.evidence import collect_evidence, render_verified, safe_url, with_sources
from rag.verification import verify_claims
from schema.schema import GroundedDraft, VerificationResponse
from utils.knowledge_refinement import refine_evidence


def evidence():
    return collect_evidence([
        Document(id="a", page_content="X10 保修 24 个月。", metadata={
            "source": "manual.pdf", "page": 2, "chunk_index": 4,
        }),
        Document(id="b", page_content="X12 保修 36 个月。", metadata={"source": "X12.txt"}),
    ], scores=[0.85, 0.80])


def check(index, item, verdict="SUPPORTED"):
    return {
        "claim_id": index, "verdict": verdict, "reason": "test",
        "evidence": [{"evidence_id": item["evidence_id"], "quote": item["text"]}],
    }


def model_for(checks):
    model = CodexChat()
    model._complete = Mock(return_value=json.dumps({"checks": checks, "missing_query": ""}))
    return model


def test_exact_excerpts_and_stable_identity_across_merges():
    ledger = evidence()
    web = search_documents([{"type": "text", "text": json.dumps({"organic": [
        {"title": "Warranty", "link": "https://example.org/product", "description": "Coverage is limited."},
        {"title": "Pricing", "url": "https://example.org/price", "snippet": "Price varies."},
    ]})}], "query")
    merged = collect_evidence(web + web, web=True, previous=ledger)
    assert merged[:2] == ledger and len(merged) == 4
    assert merged[2]["url"] == "https://example.org/product" and merged[2]["kind"] == "web"
    assert merged[2]["search_query"] == "query"
    assert merged[3]["text"] == "Price varies."
    assert ledger[0]["document_id"] == "a" and ledger[0]["score"] == 0.85
    assert len({item["evidence_id"] for item in merged}) == 4
    assert evidence() == ledger


@pytest.mark.parametrize("url", ["javascript:alert(1)", "https://user:pass@host", "file:///tmp/test", "https://[bad"])
def test_unsafe_links_are_not_rendered(url):
    assert safe_url(url) == ""
    result = search_documents({"url": url, "snippet": "result"}, "query")
    assert collect_evidence(result, web=True)[0]["url"] == ""


def test_invalid_refinement_falls_back_to_original_documents():
    ledger = evidence()
    model = CodexChat()
    model._complete = Mock(return_value=json.dumps({"bullets": [
        {"evidence_id": ledger[0]["evidence_id"], "quote": "fabricated number"}
    ]}))
    result = json.loads(refine_evidence("question", ledger, model))
    assert [r["text"] for r in result] == [r["text"] for r in ledger]


def test_citations_bound_to_input_order_with_shared_quotes():
    a, b = evidence()
    checks = [check(3, a), check(2, b), check(1, a)]
    claims = ["X10 保修 24 个月。", "X12 保修 36 个月。", "X10 有保修。"]
    rows, _ = verify_claims("compare", claims, [a, b], model_for(checks))
    text, refs = render_verified(claims, rows, [a, b])
    assert text == f"{claims[0]}【1】\n\n{claims[1]}【2】\n\n{claims[2]}【1】"
    assert len(refs) == 2
    assert refs[0]["location"] == "manual.pdf · 第 3 页 · 片段 5"
    assert "text" not in refs[0] and "search_query" not in refs[0] and refs[0]["quote"] == a["text"]
    assert "X12.txt" in with_sources(text, refs)
    with pytest.raises(ValueError):
        render_verified(["other", *claims[1:]], rows, [a, b])


@pytest.mark.parametrize("fault", ["omit", "duplicate", "foreign_id", "wrong_quote", "no_quote", "extra"])
def test_incomplete_or_invented_report_is_rejected(fault):
    ledger = evidence()
    checks = [check(1, ledger[0]), check(2, ledger[1])]
    if fault == "omit":
        checks.pop()
    elif fault == "duplicate":
        checks[1]["claim_id"] = 1
    elif fault == "foreign_id":
        checks[0]["evidence"][0]["evidence_id"] = "unknown"
    elif fault == "wrong_quote":
        checks[0]["evidence"][0]["quote"] = ledger[1]["text"]
    elif fault == "no_quote":
        checks[0]["evidence"] = []
    else:
        checks.append(check(3, ledger[0]))
    model = model_for(checks)
    with pytest.raises(ValueError):
        verify_claims("query", ["first", "second"], ledger, model)
    assert model._complete.call_count == 2


def test_numeric_mismatch_overrides_positive_label():
    ledger = evidence()
    checks, _ = verify_claims("warranty", ["X10 保修 36 个月。"], ledger, model_for([check(1, ledger[0])]))
    assert checks[0]["verdict"] == "NOT_ENOUGH_INFO"
    with pytest.raises(ValueError):
        render_verified(["X10 保修 36 个月。"], checks, ledger)


def test_nested_schema_and_no_uncited_free_text():
    spec = VerificationResponse.model_json_schema()
    assert all(s["additionalProperties"] is False for s in spec["$defs"].values())
    with pytest.raises(ValueError):
        GroundedDraft.model_validate({"claims": ["verified"], "answer": "extra prose"})
    with pytest.raises(ValueError):
        GroundedDraft(claims=["fake【1】"])


def test_streamlit_shows_sources_and_keeps_clean_history(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from agent import corrective_graph as graph
    from utils import postgres_memory

    local = evidence()[0]
    web = collect_evidence(search_documents({
        "title": "Warranty", "url": "https://example.org/warranty", "snippet": local["text"],
    }, "private query"), web=True)[0]
    claim = local["text"]
    row = {**check(1, local), "claim": claim}
    row["evidence"] += check(1, web)["evidence"]
    answer, refs = render_verified([claim], [row], [local, web])
    events = [
        {"type": "progress", "label": "verifying"},
        {"type": "final", "answer": answer, "sources": refs, "history_text": claim},
    ]
    monkeypatch.setattr(graph, "run_rag_events", lambda *args, **kwargs: iter(events))
    monkeypatch.setattr(postgres_memory, "is_available", lambda: False)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.chat_input[0].set_value("X10 保修多久？").run()
    assert not app.exception and not app.info
    assert app.expander[0].label == "查看原文依据（2 条）"
    displayed = [element.value for element in app.text]
    assert claim + "【1】【2】" in displayed
    assert "manual.pdf · 第 3 页 · 片段 5" in displayed
    assert "Warranty" in displayed and displayed.count(claim) == 2
    assert len(app.get("link_button")) == 1
    messages = app.session_state["message"]
    assert messages[-1]["content"] == claim
    assert graph._format_chat_history(messages) == f"user: X10 保修多久？\nAI Assistant: {claim}"
