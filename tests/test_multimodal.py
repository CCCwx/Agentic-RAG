"""Offline integration tests using small PDFs and a simulated vision provider."""
import json
from pathlib import Path
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
import pytest

from model.codex_cli import CodexChat
from rag import vision
from rag.crag import evaluate_documents
from rag.evidence import collect_evidence, read_visual_evidence, render_verified
from rag.pdf_ingestion import pdf_chunks, table_groups
from rag.pdf_refs import requested_refs
from rag.verification import verify_claims
from schema.schema import PageObservation, VerificationResponse
from utils.retrieval_utils import multi_query_retrieve


@pytest.fixture(autouse=True)
def isolated_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "ASSETS", tmp_path / "assets")
    monkeypatch.setenv("RAG_VISION_PROVIDER", "chat")
    monkeypatch.setenv("RAG_PDF_VISION", "on_demand")


def test_rows_keep_units_and_multilevel_headers():
    rows = [["Storm", "City", "Date", "Wind (m/s)"],
            ["Alpha", "New York\nBoston", "1.2\n1.3", "30\n20"]]
    groups = list(table_groups(rows, "Table 1", 10))
    assert len(groups) == 2
    assert all(g.startswith("Table 1\nStorm | City | Date | Wind (m/s)") for g in groups)
    assert "Alpha | New York | 1.2 | 30" in groups[0]
    assert "Alpha | Boston | 1.3 | 20" in groups[1]
    rows = [["", "Forecast (h)", None], [None, "12", "24"], ["Model", "14", "15"]]
    assert "Forecast (h)" in next(table_groups(rows, "Table 2", 20))


def make_table(path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    for i in range(2):
        page = writer.add_blank_page(width=300, height=300)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        commands = ["0.5 w"]
        for x in (20, 120, 220):
            commands.append(f"{x} 80 m {x} 180 l S")
        for y in (80, 130, 180):
            commands.append(f"20 {y} m 220 {y} l S")
        for x, y, value in [(25, 150, "City"), (125, 150, "Wind"), (25, 105, "Port"), (125, 105, str(8+i))]:
            commands.append(f"BT /F1 10 Tf {x} {y} Td ({value}) Tj ET")
        if not i:
            commands.append("BT /F1 10 Tf 20 205 Td (Table 2. Landfalls) Tj ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(commands).encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


def test_real_ruled_pdf_keeps_table_identity_across_pages(tmp_path):
    pdf = tmp_path / "table.pdf"
    make_table(pdf)
    chunks = pdf_chunks(pdf, RecursiveCharacterTextSplitter(), 200, "disabled")
    tables = [c for c in chunks if c.metadata.get("content_type") == "table"]
    assert [t.metadata["locator"] for t in tables] == ["table:2", "table:2"]
    assert [t.metadata["page"] for t in tables] == [0, 1]
    assert all("City | Wind" in t.page_content for t in tables)
    assert "Port | 9" in tables[1].page_content
    assert not vision.ASSETS.exists()


def test_picture_only_page_cached_but_not_cited_as_original_text(tmp_path):
    pdf = tmp_path / "scan.pdf"
    Image.new("RGB", (200, 100), "red").save(pdf)
    model = CodexChat()
    model._complete = Mock(return_value='{"description":"A red rectangle."}')
    splitter = RecursiveCharacterTextSplitter()
    doc = pdf_chunks(pdf, splitter, 200, "on_demand")[0]
    assert doc.metadata["locator"] == "cover"
    model._complete.assert_not_called()
    image_id = doc.metadata["image_id"]
    assert vision.read_asset(image_id).startswith(b"\x89PNG")
    indexed = pdf_chunks(pdf, splitter, 200, "index", model)[0]
    assert "A red rectangle." in indexed.page_content
    assert collect_evidence([indexed])[0]["text"] == ""
    model._complete.assert_called_once()
    vision.describe(image_id, model)
    model._complete.assert_called_once()
    image_evidence = read_visual_evidence("What color?", collect_evidence([doc]), model)
    assert model._complete.call_count == 2
    reading, = image_evidence
    assert reading["content_type"] == "visual"
    assert reading["text"] == vision.read_note(reading["observation_id"], image_id)
    with pytest.raises(ValueError):
        vision.read_note(reading["observation_id"], "0" * 64)


def report(item, quote, verdict="SUPPORTED"):
    return json.dumps({"checks": [{"claim_id": 1, "verdict": verdict,
                       "evidence": [{"evidence_id": item["evidence_id"], "quote": quote}],
                       "reason": "checked"}], "missing_query": ""})


def test_verifier_receives_original_image_and_detects_missing_asset():
    model = CodexChat()
    png = b"original-render"
    image_id = vision.save_asset(png)
    doc = Document(page_content="search only", metadata={
        "content_type": "figure", "caption": "Figure 8. Flowers", "page": 1,
        "locator": "figure:8", "image_id": image_id})
    model._complete = Mock(return_value='{"description":"Blue flowers."}')
    evidence = read_visual_evidence("Figure 8", collect_evidence([doc]), model)
    assert model._complete.call_args.args[1] is PageObservation
    model._complete.return_value = report(evidence[-1], "Blue flowers.")
    claims = ["The flowers in Figure 8 are blue."]
    rows, _ = verify_claims("color", claims, evidence, model)
    assert model._complete.call_args.args[1] is VerificationResponse
    assert model._complete.call_args.kwargs["images"] == (png,)
    _, sources = render_verified(claims, rows, evidence)
    assert "图像解读" in sources[0]["location"]
    assert sources[0]["image_id"] == image_id
    (vision.ASSETS / (image_id + ".png")).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="digest"):
        verify_claims("color", claims, evidence, model)
    with pytest.raises(ValueError):
        vision.read_asset("../../private")


def test_failed_vision_keeps_only_real_caption():
    doc = Document(page_content="synthetic", metadata={"content_type": "figure",
                   "caption": "Fig. 2. Rain", "image_id": "0" * 64})
    result = read_visual_evidence("Fig. 2", collect_evidence([doc]), Mock())
    assert [r["text"] for r in result] == ["Fig. 2. Rain"]


@pytest.mark.parametrize("claim, verdict", [
    ("Figure 19 shows a boat.", "SUPPORTED"),
    ("Figure 20 shows a boat.", "NOT_ENOUGH_INFO"),
    ("Figure 19 shows 19 boats.", "NOT_ENOUGH_INFO"),
    ("图19中有20条船。", "NOT_ENOUGH_INFO"),
])
def test_reference_outside_quote_does_not_license_a_measurement(claim, verdict):
    evidence = collect_evidence([Document(page_content="Figure 19. The boat is blue.")])
    model = CodexChat()
    model._complete = Mock(return_value=report(evidence[0], "The boat is blue."))
    checks, _ = verify_claims("q", [claim], evidence, model)
    assert checks[0]["verdict"] == verdict


def test_explicit_locator_recovers_weakly_ranked_table():
    assert requested_refs("查表3.1、Fig. 8 和 Table 5a") == {"table:3.1", "figure:8", "table:5a"}
    store = Mock()
    text = Document(page_content="general chapter")
    table = Document(page_content="rows", metadata={"locator": "table:5a", "content_type": "table"})
    store.as_retriever.return_value.invoke.return_value = [text]
    store.similarity_search.return_value = [table]
    docs = multi_query_retrieve(store, ["Table 5a"])
    assert store.similarity_search.call_args.kwargs["filter"] == {"locator": "table:5a"}
    ranker = Mock()
    ranker.compute_scores.return_value = [0.96, 0.10]
    result = evaluate_documents(docs, ["Table 5a"], ranker)
    assert result.documents[0] == table


def test_layout_records_do_not_displace_all_prose():
    store = Mock()
    caption = Document(page_content="Caption", metadata={"content_type": "figure"})
    relevant = Document(page_content="Precise amount")
    store.as_retriever.return_value.invoke.return_value = [caption]
    store.similarity_search.return_value = [caption, relevant]
    assert multi_query_retrieve(store, ["amount"], 1) == [caption, relevant]


def test_unchanged_pdf_reuses_layout_and_refreshes_damaged_image(tmp_path, monkeypatch):
    from rag import vector_store
    from types import SimpleNamespace

    image = tmp_path / "scan.pdf"
    Image.new("RGB", (180, 90), "green").save(image)
    settings = SimpleNamespace(pdf_cache=tmp_path / "cache", vision_mode="on_demand",
                               splitter=RecursiveCharacterTextSplitter(), config={"chunk_size": 500})
    parse = Mock(wraps=pdf_chunks)
    monkeypatch.setattr(vector_store, "pdf_chunks", parse)
    read = vector_store.VectorStoreService._pdf_documents
    first = read(settings, image, image.name)
    assert read(settings, image, image.name) == first
    assert parse.call_count == 1
    asset = first[0].metadata["image_id"]
    (vision.ASSETS / (asset + ".png")).write_bytes(b"corrupted")
    assert read(settings, image, image.name) == first
    assert parse.call_count == 2
    Image.new("RGB", (180, 90), "blue").save(image)
    assert read(settings, image, image.name)[0].metadata["image_id"] != asset
    assert parse.call_count == 3


def test_cli_uses_private_temporary_images(monkeypatch):
    import subprocess
    from model import codex_cli
    paths = []

    def fake_run(args, **kwargs):
        for i, arg in enumerate(args):
            if arg == "--image":
                path = Path(args[i + 1])
                assert path.parent == Path(kwargs["cwd"])
                paths.append(path)
        assert [p.read_bytes() for p in paths] == [b"first", b"second"]
        Path(args[args.index("--output-last-message") + 1]).write_text('{"description":"ok"}')
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(codex_cli, "_codex_path", lambda: "codex")
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = vision.ImageModel(CodexChat(), [b"first", b"second"]).with_structured_output(PageObservation).invoke("read")
    assert result.description == "ok"
    assert all(not p.exists() for p in paths)
