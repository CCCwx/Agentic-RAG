"""Match explicit figure/table references without confusing them with measured values."""
import re

REFERENCE = re.compile(
    r"(?P<kind>图|表|(?<![A-Za-z])(?:fig(?:ure)?\.?|table))\s*"
    r"(?P<number>\d+(?:\.\d+)*[a-z]?)(?![A-Za-z0-9])", re.I,
)


def reference_key(match: re.Match) -> str:
    label = match["kind"].lower()
    kind = "table" if label in ("表", "table") else "figure"
    return kind + ":" + match["number"].lower()


def requested_refs(query: str) -> set[str]:
    refs = {reference_key(m) for m in REFERENCE.finditer(query)}
    if re.search(r"封面|\b(?:front\s+)?cover\b", query, re.I):
        refs.add("cover")
    return refs


def visual_question(query: str) -> bool:
    return bool(re.search(
        r"图|照片|颜色|封面|柱高|扇区|曲线|截图|扫描件|配色|"
        r"\b(chart|photo\w*|picture|plot|image|map|diagram|colou?rs?|legend|cover|"
        r"fig(?:ure)?|histogram|bars?|scans?|screenshots?)\b", query, re.I,
    ))
