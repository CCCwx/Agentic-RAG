"""Stable evidence IDs, exact excerpts and application-owned citations."""
from hashlib import sha256
import json
from pathlib import PureWindowsPath
import re
from typing import Literal, TypedDict
from urllib.parse import urlsplit

from langchain_core.documents import Document

from schema.schema import EvidenceQuote
from rag.pdf_refs import requested_refs, visual_question
from rag.vision import describe, image_requests_enabled
from utils.logger_handler import logger


class Evidence(TypedDict):
    evidence_id: str
    kind: Literal["local", "web"]
    document_id: str | None
    source: str
    url: str
    search_query: str
    page: int | None
    chunk_index: int | None
    score: float | None
    content_type: str
    locator: str
    image_id: str
    observation_id: str
    bbox: str
    ocr_confidence: float | None
    visual_rank: int | None
    text: str


def safe_url(value: str) -> str:
    if not isinstance(value, str) or re.search(r'[\s<>"`\\\x00-\x1f]', value):
        return ""
    try:
        parts = urlsplit(value)
        if parts.scheme in {"http", "https"} and parts.hostname and parts.username is None:
            return value
    except ValueError:
        pass
    return ""


def collect_evidence(
    docs: list[Document], *, web: bool = False, scores: list[float] | None = None,
    previous: list[Evidence] | None = None,
) -> list[Evidence]:
    """Retain source provenance when adding web results or supplementary retrievals."""
    ledger = {item["evidence_id"]: item for item in previous or []}
    for i, doc in enumerate(docs):
        meta = doc.metadata
        text = doc.page_content.strip()
        if not text:
            continue
        source = str(meta.get("source") or "本地资料")
        url = ""
        if web:
            url = safe_url(meta.get("url") or meta.get("link") or source)
            source = str(meta.get("title") or "网络检索摘要")
        elif PureWindowsPath(source).is_absolute():
            source = PureWindowsPath(source).name
        kind = "web" if web else "local"
        content_type = "text" if web else meta.get("content_type", "text")
        if content_type in ("figure", "image"):
            # Index-only hints and generated descriptions must never become raw quotations.
            text = meta.get("caption", "")
        page, chunk = meta.get("page"), meta.get("chunk_index")
        key = [kind, url or source, doc.id, page, chunk, text]
        eid = "E" + sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:12]
        ledger.setdefault(eid, {
            "evidence_id": eid, "kind": kind, "document_id": doc.id,
            "source": " ".join(source.split()), "url": url, "page": page,
            "search_query": str(meta.get("query") or "") if web else "",
            "chunk_index": chunk, "score": scores[i] if scores is not None else None,
            "content_type": content_type, "locator": meta.get("locator", "") if not web else "",
            "image_id": meta.get("image_id", "") if not web else "", "observation_id": "",
            "bbox": meta.get("bbox", "") if not web else "",
            "ocr_confidence": meta.get("ocr_confidence") if content_type == "ocr" else None,
            "visual_rank": meta.get("visual_rank") if not web else None,
            "text": text,
        })
    return list(ledger.values())


def read_visual_evidence(query: str, evidence: list[Evidence], model) -> list[Evidence]:
    """Attach question-specific readings for at most two selected pages."""
    if not image_requests_enabled():
        return [e for e in evidence if e["text"] and e["content_type"] != "visual"]
    refs = requested_refs(query)
    has_table = any(e["content_type"] == "table" for e in evidence)
    exact = any(e["locator"] in refs for e in evidence)
    seen = {e["image_id"] for e in evidence if e["content_type"] == "visual"}
    result = list(evidence)
    for item in evidence:
        image_id = item["image_id"]
        if len(seen) >= 2:
            break
        if not image_id or image_id in seen or item["content_type"] not in ("figure", "image"):
            continue
        if refs and item["locator"] not in refs:
            # An uncaptioned scan can contain a figure number only visible in its pixels.
            if exact or not item.get("visual_rank") or item["content_type"] != "image":
                continue
        if not refs and has_table and not visual_question(query):
            continue
        seen.add(image_id)
        try:
            text, note_id = describe(image_id, model, query)
        except Exception as exc:
            logger.warning("PDF image unavailable (%s). Keeping text evidence.", type(exc).__name__)
            continue
        if text:
            key = item["evidence_id"] + note_id
            result.append({**item, "evidence_id": "E" + sha256(key.encode()).hexdigest()[:12],
                           "content_type": "visual", "text": text, "observation_id": note_id})
    return [e for e in result if e["text"]]


def evidence_json(evidence: list[Evidence]) -> str:
    # Do not give the verifier relevance scores, summaries, or past verdicts.
    rows = []
    for item in evidence:
        row = {"evidence_id": item["evidence_id"], "text": item["text"]}
        if item["content_type"] != "text":
            row["content_type"] = item["content_type"]
        rows.append(row)
    return json.dumps(rows, ensure_ascii=False)


def check_quote(ref: EvidenceQuote, by_id: dict[str, Evidence]) -> None:
    item = by_id.get(ref.evidence_id)
    if not item or not ref.quote.strip() or ref.quote not in item["text"]:
        raise ValueError("Unknown evidence ID or excerpt absent from that source")


def location(item: Evidence) -> str:
    parts = [item["source"]]
    if item["kind"] == "web":
        if item["url"]:
            parts.append(item["url"])
    else:
        if isinstance(item["page"], int):
            parts.append(f"第 {item['page'] + 1} 页")
        if isinstance(item["chunk_index"], int):
            parts.append(f"片段 {item['chunk_index'] + 1}")
        label = {"table": "表格提取", "figure": "图注", "visual": "图像解读（模型生成）",
                 "ocr": "OCR 文字（自动识别）"}.get(item["content_type"])
        if label:
            parts.append(label)
    return " · ".join(parts)


def render_verified(claims: list[str], checks: list[dict], evidence: list[Evidence]) -> tuple[str, list[dict]]:
    """Bind published text to the exact verified draft. One reference per distinct excerpt."""
    by_id = {item["evidence_id"]: item for item in evidence}
    refs = {}
    lines = []
    if not claims:
        raise ValueError("Empty verified draft")
    for i, (claim, check) in enumerate(zip(claims, checks, strict=True), 1):
        if (check["claim_id"] != i or check["claim"] != claim or
                check["verdict"] != "SUPPORTED" or not check["evidence"]):
            raise ValueError("Unverified draft")
        numbers = []
        for ref in check["evidence"]:
            quote = EvidenceQuote.model_validate(ref)
            check_quote(quote, by_id)
            item = by_id[quote.evidence_id]
            key = (quote.evidence_id, quote.quote)
            if key not in refs:
                refs[key] = {
                    "number": len(refs) + 1, "location": location(item), "quote": quote.quote,
                    **{k: v for k, v in item.items() if k not in ("text", "search_query")},
                }
            numbers.append(refs[key]["number"])
        lines.append(claim + "".join(f"【{n}】" for n in dict.fromkeys(numbers)))
    return "\n\n".join(lines), list(refs.values())


def with_sources(answer: str, sources: list[dict]) -> str:
    if not sources:
        return answer
    notes = [f"【{r['number']}】{r['location']}\n{r['quote']}" for r in sources]
    return answer + "\n\n参考资料\n\n" + "\n\n".join(notes)
