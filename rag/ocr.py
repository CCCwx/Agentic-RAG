"""Local OCR. Only recognized text enters retrieval and verification."""
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from threading import Lock

from filelock import FileLock
from langchain_core.documents import Document

from rag.pdf_refs import REFERENCE, reference_key
from rag import vision


_LOCK = Lock()
MIN_CONFIDENCE = 0.65
ENGINE = "rapidocr-onnxruntime"


def ocr_identity():
    try:
        release = version(ENGINE)
    except ImportError:
        raise RuntimeError("本地 OCR 需要执行 python -m pip install -r requirements-ocr.txt") from None
    return [ENGINE, release, MIN_CONFIDENCE, 1]


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    from model.weights import ocr_paths

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1,
                    text_score=MIN_CONFIDENCE, **ocr_paths())


def recognize(image_id):
    """Cache local OCR by engine and page. Boxes are pixel coordinates on the rendered PNG."""
    key = sha256(json.dumps([ocr_identity(), image_id]).encode()).hexdigest()
    path = vision.ASSETS / (key + ".ocr.json")
    with FileLock(str(path) + ".lock"):
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached["image_id"] == image_id and isinstance(cached["lines"], list):
                    return cached["lines"]
            except (ValueError, KeyError, TypeError, OSError):
                pass
        png = vision.read_asset(image_id)
        with _LOCK:
            result, _ = _engine()(png)
        lines = []
        for box, text, score in result or []:
            if not text.strip() or not MIN_CONFIDENCE <= float(score) <= 1:
                continue
            xs, ys = zip(*box)
            bounds = [round(float(v)) for v in (min(xs), min(ys), max(xs), max(ys))]
            lines.append({"text": text.strip(), "score": round(float(score), 4), "bounds": bounds})
        data = {"image_id": image_id, "lines": lines}
        vision.write_cache(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))
        return lines


def ocr_documents(image_id, page, size, locators):
    """Keep lines intact and expose only the words that the engine could read."""
    lines = recognize(image_id)
    if not lines:
        return
    detected = {reference_key(m) for row in lines if (m := REFERENCE.match(row["text"]))}
    labels = locators or detected
    shared = next(iter(labels)) if len(labels) == 1 else ""
    group = []
    used = 0
    for line in lines:
        if group and used + len(line["text"]) > size:
            yield _document(group, page, image_id, shared)
            group, used = [], 0
        group.append(line)
        used += len(line["text"]) + 1
    if group:
        yield _document(group, page, image_id, shared)


def _document(lines, page, image_id, locator):
    if not locator:
        labels = {reference_key(m) for row in lines if (m := REFERENCE.match(row["text"]))}
        locator = next(iter(labels)) if len(labels) == 1 else ""
    left, top, right, bottom = zip(*(row["bounds"] for row in lines))
    return Document(page_content="\n".join(row["text"] for row in lines), metadata={
        "content_type": "ocr", "image_id": image_id, "page": page, "locator": locator,
        "ocr_confidence": min(row["score"] for row in lines),
        "bbox": f"{min(left)},{min(top)},{max(right)},{max(bottom)}",
    })
