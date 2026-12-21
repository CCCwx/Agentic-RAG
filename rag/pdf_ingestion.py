"""Supplement the original PDF text with row-preserving tables, captions and rendered pages."""
from io import BytesIO
from pathlib import Path
import re
from threading import Lock

from langchain_core.documents import Document

from rag.pdf_refs import REFERENCE, reference_key
from rag.vision import describe, save_asset

# PDFium must not be called concurrently from multiple Python threads.
_RENDER_LOCK = Lock()


def render_page(path, number):
    import pypdfium2 as pdfium

    with _RENDER_LOCK, pdfium.PdfDocument(path) as pdf:
        page = pdf[number]
        try:
            scale = min(3, 2000 / max(page.get_size()))
            bitmap = page.render(scale=scale)
            try:
                output = BytesIO()
                bitmap.to_pil().save(output, format="PNG")
                return output.getvalue()
            finally:
                bitmap.close()
        finally:
            page.close()


def _clean_page(obj):
    # Diagonal watermarks cross unrelated cells. Filled background rectangles can
    # add spurious subcolumns to tables whose borders are thin rectangles.
    if obj["object_type"] == "char":
        a, b, *_ = obj["matrix"]
        return abs(b) <= abs(a) * 0.05
    return obj["object_type"] != "rect" or min(obj["width"], obj["height"]) <= 2


def _captions(lines):
    for i, line in enumerate(lines):
        match = REFERENCE.match(line["text"])
        if not match:
            continue
        text = line["text"]
        # Keep wrapped English captions intact instead of cutting off panel labels.
        prev = line
        for following in lines[i + 1:i + 14]:
            gap = following["top"] - prev["bottom"]
            if (gap > 0.8 * (prev["bottom"] - prev["top"]) or
                    following["x0"] < line["x0"] - 8 or
                    REFERENCE.match(following["text"]) or len(text) > 1200):
                break
            text += "\n" + following["text"]
            prev = following
        yield reference_key(match), text, line["top"]


def _cells(row):
    return [" ".join((cell or "").split()) for cell in row]


def _expand_row(row):
    """Align stacked subrows only when multiple numeric columns have matching lengths."""
    columns = [[s.strip() for s in (cell or "").splitlines() if s.strip()] for cell in row]
    n = max(map(len, columns), default=0)
    numeric = sum(len(col) == n and all(re.match(r"\d", value) for value in col) for col in columns)
    if n > 1 and numeric >= 2 and all(len(col) in (0, 1, n) for col in columns):
        for i in range(n):
            yield [col[i] if len(col) == n else " ".join(col) for col in columns]
    else:
        yield _cells(row)


def table_groups(rows, title, size):
    """Repeat the table identity and column titles in every group. Never split a row."""
    headers = [_cells(rows[0])]
    start = 1
    if len(rows) > 2 and (None in rows[0] or not headers[0][0]) and not rows[1][0]:
        headers.append(_cells(rows[1]))
        start = 2
    prefix = "\n".join([title, *(" | ".join(row) for row in headers)]).strip()
    group = []
    for row in rows[start:]:
        for values in _expand_row(row):
            if not any(values):
                continue
            line = " | ".join(values)
            if group and len("\n".join([*group, line])) > size:
                yield "\n".join([prefix, *group])
                group = []
            group.append(line)
    if group:
        yield "\n".join([prefix, *group])


def _tables(page, captions, previous, size):
    continued = {}
    chunks = []
    for table in page.find_tables():
        rows = table.extract()
        if len(rows) < 2 or len(rows[0]) < 2 or sum(bool(s) for s in _cells(rows[0])) < 1:
            continue
        if not any(sum(bool(s) for s in _cells(row)) >= 2 for row in rows[1:]):
            continue
        header = tuple(_cells(rows[0]))
        above = [(key, title) for key, title, y in captions
                 if key.startswith("table:") and 0 < table.bbox[1] - y < 140]
        key, title = above[-1] if above else previous.get(header, ("", ""))
        if title:
            continued[header] = key, title
        for text in table_groups(rows, title, size):
            chunks.append(Document(page_content=text, metadata={
                "content_type": "table", "locator": key,
                "bbox": ",".join(f"{v:.2f}" for v in table.bbox),
            }))
    return chunks, continued


def _regions(page, previous, size):
    filtered = page.filter(_clean_page)
    captions = list(_captions(filtered.extract_text_lines(return_chars=False)))
    tables, previous = _tables(filtered, captions, previous, size)
    figures = [(key, text) for key, text, _ in captions if key.startswith("figure:")]
    picture = any(abs(i["width"] * i["height"]) >= page.width * page.height * .025 for i in page.images)
    chart = len(filtered.lines) + len(filtered.curves) >= 20 and not tables
    return tables, previous, figures, picture or chart or bool(figures)


def pdf_chunks(path: Path, splitter, size, mode, model=None):
    """Keep body text for recall. Structured rows and whole captions have their own boundaries."""
    import pdfplumber
    from utils.file_handler import pdf_loader

    pages = pdf_loader(str(path))
    chunks = splitter.split_documents(pages)
    previous = {}
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages):
            try:
                tables, previous, figures, has_visual = _regions(page, previous, size)
                if not tables and not has_visual:
                    continue
                image_id = save_asset(render_page(path, number)) if mode != "disabled" else ""
                for doc in tables:
                    doc.metadata.update(page=number, image_id=image_id)
                    chunks.append(doc)
                if not has_visual:
                    continue
                if mode == "ocr":
                    from rag.ocr import ocr_documents
                    chunks.extend(ocr_documents(image_id, number, size, {key for key, _ in figures}))
                    # Preserve native captions but never mark them as remote vision inputs.
                    image_id = ""
                description = ""
                if mode == "index":
                    description, _ = describe(image_id, model)
                if not figures and not image_id:
                    continue
                for key, caption in figures or [("cover" if number == 0 else "", "")]:
                    marker = "封面 cover" if key == "cover" else "图片 image"
                    # Search hints (including the model description) are never verbatim citations.
                    search_text = caption or f"{path.stem} {marker}\n{pages[number].page_content[:300]}"
                    if description:
                        search_text += "\n" + description
                    chunks.append(Document(page_content=search_text, metadata={
                        "page": number, "locator": key, "content_type": "figure" if caption else "image",
                        "image_id": image_id, "caption": caption,
                    }))
            finally:
                page.close()
    return chunks
