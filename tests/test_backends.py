"""Provider and local OCR tests. No provider credentials or external network."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from pydantic import ValidationError

from agent import corrective_graph as graph
from model.codex_cli import CodexChat
from model.compatible import CompatibleChat
from model.factory import create_chat_model, vision_model_for
from rag import ocr, vision
from rag.evidence import collect_evidence, read_visual_evidence
from rag.pdf_ingestion import pdf_chunks
from rag.verification import verify_claims
from schema.schema import IntentResponse


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(vision, "ASSETS", tmp_path / "assets")
    monkeypatch.setenv("RAG_CHAT_PROVIDER", "api")
    monkeypatch.setenv("RAG_API_BASE_URL", "https://chat.example/v1/")
    monkeypatch.setenv("RAG_API_MODEL", "test-chat")
    monkeypatch.setenv("RAG_API_KEY", "test-token")
    monkeypatch.setenv("RAG_API_FORMAT", "json_object")
    monkeypatch.setenv("RAG_VISION_PROVIDER", "chat")
    monkeypatch.setenv("RAG_PDF_VISION", "on_demand")
    for name in ("BASE_URL", "MODEL", "KEY", "FORMAT"):
        monkeypatch.delenv("RAG_VISION_API_" + name, raising=False)


def success(message):
    return httpx.Response(200, json={"choices": [{"message": {"content": message}}]})


@pytest.mark.parametrize("mode", ["json_object", "json_schema", "prompt"])
def test_api_format_and_schema_validation(monkeypatch, mode):
    post = Mock(return_value=success('{"response":"Retrieval Needed"}'))
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("RAG_API_FORMAT", mode)
    model = create_chat_model()
    assert isinstance(model, CompatibleChat)
    result = model.with_structured_output(IntentResponse).invoke("question")
    assert result.response == "Retrieval Needed"
    params = post.call_args.kwargs
    body = params["json"]
    assert post.call_args.args[0] == "https://chat.example/v1/chat/completions"
    assert params["headers"]["Authorization"] == "Bearer test-token"
    assert not params["follow_redirects"]
    assert body["model"] == "test-chat"
    if mode == "prompt":
        assert "response_format" not in body
    else:
        assert body["response_format"]["type"] == mode
    if mode == "json_schema":
        assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    post.return_value = success('{"response":"maybe"}')
    with pytest.raises(ValidationError):
        model.with_structured_output(IntentResponse).invoke("question")
    post.return_value = success("Hello")
    assert model.invoke("greeting").content == "Hello"
    assert "response_format" not in post.call_args.kwargs["json"]


def test_api_errors_are_redacted_and_endpoint_is_required(monkeypatch):
    monkeypatch.setattr(httpx, "post", Mock(return_value=httpx.Response(401, text="private text")))
    with pytest.raises(RuntimeError, match="401") as error:
        create_chat_model().invoke("private text")
    assert "private" not in str(error.value) and "test-token" not in str(error.value)
    monkeypatch.delenv("RAG_API_BASE_URL")
    with pytest.raises(ValueError, match="RAG_API_BASE_URL"):
        create_chat_model()
    assert isinstance(create_chat_model("codex"), CodexChat)


def test_vision_override_never_reuses_key_across_hosts(monkeypatch):
    chat = create_chat_model()
    assert vision_model_for(chat) is chat
    monkeypatch.setenv("RAG_VISION_PROVIDER", "api")
    monkeypatch.setenv("RAG_VISION_API_BASE_URL", "https://images.example/v1")
    monkeypatch.setenv("RAG_VISION_API_MODEL", "vision-model")
    post = Mock(return_value=success('{"description":"Blue"}'))
    monkeypatch.setattr(httpx, "post", post)
    image_id = vision.save_asset(b"abc")
    text, note_id = vision.describe(image_id, chat, "color")
    assert text == "Blue"
    assert "Authorization" not in post.call_args.kwargs["headers"]
    monkeypatch.setenv("RAG_VISION_API_KEY", "other-token")
    monkeypatch.setenv("RAG_VISION_API_BASE_URL", "https://second.example/v1")
    vision.describe(image_id, chat, "color")
    assert post.call_count == 2
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer other-token"}
    request = post.call_args.kwargs["json"]
    assert request["model"] == "vision-model"
    assert request["messages"][1]["content"][1]["image_url"]["url"] == "data:image/png;base64,YWJj"
    post.return_value = success(json.dumps({
        "checks": [{"claim_id": 1, "verdict": "SUPPORTED", "reason": "matches",
                    "evidence": [{"evidence_id": "image", "quote": "Blue"}]}], "missing_query": "",
    }))
    row = collect_evidence([Document(page_content=text)])[0]
    row.update(content_type="visual", image_id=image_id, observation_id=note_id, evidence_id="image")
    assert verify_claims("color", ["Blue"], [row], chat)[0][0]["verdict"] == "SUPPORTED"
    assert post.call_args.args[0] == "https://second.example/v1/chat/completions"
    assert post.call_args.kwargs["json"]["messages"][1]["content"][1]["type"] == "image_url"


@pytest.mark.parametrize("mode", ["ocr", "disabled"])
def test_text_only_modes_reject_stale_images(monkeypatch, mode):
    monkeypatch.setenv("RAG_PDF_VISION", mode)
    monkeypatch.setattr("rag.evidence.describe", lambda *a: pytest.fail("Unexpected image reading"))
    figure, = collect_evidence([Document(page_content="Figure 1", metadata={
        "image_id": "old", "content_type": "figure", "caption": "Caption",
    })])
    stale = dict(figure, content_type="visual", text="Blue", evidence_id="old-visual")
    assert read_visual_evidence("color", [figure], Mock()) == [figure]
    assert read_visual_evidence("color", [figure, stale], Mock()) == [figure]
    with pytest.raises(ValueError, match="disabled"):
        verify_claims("color", ["Blue"], [stale], Mock())


def test_real_http_graph_on_ocr_scan_without_cli(monkeypatch, tmp_path):
    # This fixture supplies deterministic detections. The OCR wheel remains optional.
    monkeypatch.setenv("RAG_PDF_VISION", "ocr")
    png_box = [[5, 7], [90, 7], [90, 15], [5, 15]]
    fake = Mock(return_value=([[png_box, "Warranty: 24 months.", .97],
                               [png_box, "noise", .12]], []))
    monkeypatch.setattr(ocr, "_engine", lambda: fake)
    monkeypatch.setattr(ocr, "ocr_identity", lambda: ["test", 1])
    monkeypatch.setattr(CodexChat, "_complete", lambda *a, **kw: pytest.fail("Unexpected Codex request"))
    monkeypatch.setattr("rag.evidence.describe", lambda *a: pytest.fail("Unexpected remote vision"))
    pdf = tmp_path / "scan.pdf"
    Image.new("RGB", (220, 120), "white").save(pdf)
    split = RecursiveCharacterTextSplitter()
    docs = pdf_chunks(pdf, split, 100, "ocr")
    assert pdf_chunks(pdf, split, 100, "ocr") == docs
    fake.assert_called_once()
    doc, = docs
    assert doc.page_content == "Warranty: 24 months."
    assert doc.metadata["ocr_confidence"] == .97 and doc.metadata["bbox"] == "5,7,90,15"
    doc.metadata.update(source="scan.pdf", chunk_index=0)
    assert read_visual_evidence("image", collect_evidence(docs), Mock())[0]["content_type"] == "ocr"
    responses = {
        "IntentResponse": {"response": "Retrieval Needed"},
        "ExpandedQueriesResponse": {"queries": ["Warranty?"]},
        "GroundedDraft": {"claims": ["Warranty: 24 months."]},
        "VerificationResponse": {"checks": [{
            "claim_id": 1, "verdict": "SUPPORTED", "reason": "scan", "evidence": [{
                "evidence_id": collect_evidence(docs)[0]["evidence_id"], "quote": "24 months."
            }]}], "missing_query": ""},
        "UtilityResponse": {"response": "Useful"},
    }
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            name = request["response_format"]["json_schema"]["name"]
            reply = json.dumps({"choices": [{"message": {"content": json.dumps(responses[name])}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            monkeypatch.setenv("RAG_API_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
            monkeypatch.setenv("RAG_API_FORMAT", "json_schema")
            monkeypatch.setattr(graph, "chat_model", create_chat_model())
            monkeypatch.setattr(graph, "_get_vector_store", Mock())
            monkeypatch.setattr(graph, "multi_query_retrieve", Mock(return_value=docs))
            ranker = Mock()
            ranker.compute_scores.return_value = [.97]
            monkeypatch.setattr(graph, "_get_reranker", lambda: ranker)
            event = list(graph.run_rag_events("Warranty?"))[-1]
        finally:
            server.shutdown()
            thread.join()
    assert event["answer"] == "Warranty: 24 months.【1】"
    assert "OCR" in event["sources"][0]["location"]
    assert len(requests) == 5
    assert all(isinstance(msg["content"], str) for r in requests for msg in r["messages"])
    assert "image_url" not in json.dumps(requests)
