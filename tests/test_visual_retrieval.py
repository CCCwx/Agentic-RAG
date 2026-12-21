"""Check hybrid page retrieval without model downloads or external services."""
from io import BytesIO
from unittest.mock import Mock

from langchain_core.documents import Document
import numpy as np
from PIL import Image
import pytest

from model import weights
from model.siglip import SiglipEncoder
from rag import vision
from rag.crag import evaluate_documents
from rag.evidence import collect_evidence, read_visual_evidence
from rag.visual_index import VisualIndex, create_visual_index, maxsim
from utils.retrieval_utils import multi_query_retrieve


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "ASSETS", tmp_path / "assets")
    monkeypatch.setenv("RAG_PDF_VISION", "on_demand")
    monkeypatch.setenv("RAG_VISION_PROVIDER", "chat")
    monkeypatch.delenv("RAG_VISUAL_RETRIEVER", raising=False)


class Encoder:
    name = "fake"
    revision = "test"
    dimension = 2

    def __init__(self):
        self.calls = []

    def encode_page(self, png):
        self.calls.append(png)
        return np.array([[1., 0.], [0., 1.]] if png == b"target" else [[-1., 0.]])

    def encode_query(self, text):
        return np.array([[1., 0.], [0., 1.]], dtype=np.float32)


def picture(key, data=b"target", label="", caption=""):
    return Document(id=key, page_content=caption or "image", metadata={
        "content_type": "figure" if caption else "image",
        "page": 2, "chunk_index": 0, "source": "sample.pdf", "image_id": vision.save_asset(data),
        "caption": caption, "locator": label,
    })


def text_store(*docs):
    store = Mock()
    store.as_retriever.return_value.invoke.return_value = list(docs)
    store.similarity_search.return_value = []
    return store


def test_siglip_preprocessing_and_normalized_cosine():
    model = SiglipEncoder()
    model._vision = Mock()
    model._text = Mock()
    model._tokenizer = Mock()
    model._tokenizer.encode.return_value = [10, 11]
    model._tokenizer.eos_id.return_value = 1
    model._tokenizer.pad_id.return_value = 0
    model._text.run.return_value = [np.array([[0., 2.]])]
    model._vision.run.return_value = [np.array([[3., 4.]])]
    png = BytesIO()
    Image.new("RGB", (50, 90), "red").save(png, format="PNG")
    page = model.encode_page(png.getvalue())
    tokens = model.encode_query("Red 红色")
    pixels = model._vision.run.call_args.args[1]["pixel_values"]
    assert pixels.shape == (1, 3, 224, 224)
    assert pixels[0, :, 0, 0].tolist() == [1., -1., -1.]
    ids = model._text.run.call_args.args[1]["input_ids"]
    assert ids.tolist() == [[10, 11, 1] + [0] * 61]
    assert maxsim(tokens, page) == pytest.approx(.8)
    model._text.run.return_value = [np.zeros((1, 2))]
    with pytest.raises(ValueError, match="Invalid"):
        model.encode_query("bad")


def test_exact_maxsim_and_cache_membership(tmp_path):
    encoder = Encoder()
    query = encoder.encode_query("test")
    assert maxsim(query, encoder.encode_page(b"target")) == 2
    assert maxsim(query, encoder.encode_page(b"other")) == -1
    encoder.calls.clear()
    index = VisualIndex(tmp_path, encoder)
    docs = {"a": picture("a", b"other"), "b": picture("b"), "c": picture("c")}
    index.sync(docs)
    assert encoder.calls == [b"other", b"target"]
    top, = index.search("image", 1)
    assert [doc.id for doc in top.documents] == ["b", "c"]
    assert top.score == 2
    second = VisualIndex(tmp_path, encoder)
    second.sync({"a": docs["a"]})
    assert second.search("test", 5)[0].documents[0].id == "a"
    assert len(encoder.calls) == 2
    for path in second.directory.glob("*.npy"):
        path.write_bytes(b"bad")
    second.sync({"a": docs["a"]})
    assert encoder.calls[-1] == b"other" and len(encoder.calls) == 3
    encoder.revision = "next"
    VisualIndex(tmp_path, encoder).sync({"a": docs["a"]})
    assert len(encoder.calls) == 4
    second.sync({})
    assert second.search("test", 1) == []


def test_visual_hit_reaches_reader_without_caption(tmp_path, monkeypatch):
    index = VisualIndex(tmp_path, Encoder())
    index.sync({"a": picture("a")})
    query = "What color is the boat in the photo?"
    docs = multi_query_retrieve(text_store(), [query], visual_index=index)
    ranker = Mock()
    ranker.compute_scores.return_value = [.01]
    result = evaluate_documents(docs, [query], ranker)
    assert result.decision == "Ambiguous" and result.score == .01
    assert result.ranking[0]["visual_rank"] == 1
    evidence = collect_evidence(result.documents)
    assert evidence[0]["text"] == ""
    describe = Mock(return_value=("A red boat", "note"))
    monkeypatch.setattr("rag.evidence.describe", describe)
    reading, = read_visual_evidence(query, evidence, Mock())
    assert reading["text"] == "A red boat" and reading["visual_rank"] == 1
    assert reading["document_id"] == "a" and reading["content_type"] == "visual"
    describe.assert_called_once()


def test_hybrid_dedup_and_explicit_reference_priority(tmp_path):
    index = VisualIndex(tmp_path, Encoder())
    shared = picture("b", caption="Figure 2. A boat", label="figure:2")
    exact = picture("a", b"other", "figure:1", "Figure 1. A map")
    index.sync({"a": exact, "b": shared})
    docs = multi_query_retrieve(text_store(shared), ["Figure 1"], visual_index=index)
    assert len(docs) == 2 and docs[0].metadata["visual_rank"] == 1
    assert "visual_rank" not in shared.metadata
    ranker = Mock()
    ranker.compute_scores.return_value = [.99, .02]
    result = evaluate_documents(docs, ["Figure 1"], ranker)
    assert result.documents[0].id == "a"
    assert result.ranking[0]["locator_match"]
    ranker.compute_scores.return_value = [.4, .8]
    result = evaluate_documents(docs, ["what is in the picture?"], ranker)
    assert result.documents[0].id == "b"
    assert result.ranking[0]["fusion_score"] == pytest.approx(2 / 61)
    assert result.ranking[1]["fusion_score"] == pytest.approx(1 / 62)


def test_unrelated_images_do_not_displace_strong_prose(tmp_path):
    index = VisualIndex(tmp_path, Encoder())
    index.sync({"a": picture("a")})
    doc = Document(page_content="24 months", id="contract")
    docs = multi_query_retrieve(text_store(doc), ["warranty?"], visual_index=index)
    ranker = Mock()
    ranker.compute_scores.return_value = [.99, .85]
    result = evaluate_documents(docs, ["warranty?"], ranker)
    assert result.documents == [doc] and result.decision == "Correct"
    index.encoder.encode_query = Mock(side_effect=RuntimeError("bad model"))
    assert multi_query_retrieve(text_store(doc), ["question"], visual_index=index) == [doc]


def test_disabled_and_ocr_modes(tmp_path, monkeypatch):
    assert create_visual_index({}, "on_demand", tmp_path) is None
    monkeypatch.setenv("RAG_VISUAL_RETRIEVER", "siglip2")
    assert create_visual_index({}, "disabled", tmp_path) is None
    assert isinstance(create_visual_index({}, "ocr", tmp_path).encoder, SiglipEncoder)
    monkeypatch.setenv("RAG_PDF_VISION", "ocr")
    index = VisualIndex(tmp_path, Encoder())
    doc = picture("a")
    doc.metadata["content_type"] = "ocr"
    doc.page_content = "a label"
    index.sync({"a": doc})
    docs = multi_query_retrieve(text_store(), ["image"], visual_index=index)
    monkeypatch.setattr("rag.evidence.describe", lambda *args: pytest.fail("OCR must stay local"))
    assert read_visual_evidence("image", collect_evidence(docs), Mock())[0]["text"] == "a label"


def test_weights_are_local_to_checkpoints(tmp_path, monkeypatch):
    import huggingface_hub
    root = tmp_path / "checkpoints"
    monkeypatch.setattr(weights, "CHECKPOINTS", root)
    previous = tmp_path / "old"
    previous.write_bytes(b"weights")
    lookup = Mock(side_effect=[str(previous), None])
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)

    def download(repo, filename, *, revision, local_dir, cache_dir):
        assert local_dir == root / repo / revision and cache_dir.is_relative_to(root)
        (local_dir / filename).write_text("config", encoding="utf-8")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    target = root / "models" / "test" / "rev"
    for _ in range(2):
        assert weights.pinned_snapshot("models/test", "rev", ["model", "config"]) == str(target)
        assert (target / "model").read_bytes() == b"weights"
    assert lookup.call_count == 2
