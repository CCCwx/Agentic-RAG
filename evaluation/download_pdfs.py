"""Fetch the two public benchmark PDFs and check their pinned SHA-256 digests."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil


def prepare(language: str) -> Path:
    spec_path = Path(__file__).with_name(f"pdf_{language}.json")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    destination = Path("output/pdf") / spec["file"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            staged = Path(temp.name)
        try:
            with urlopen(spec["url"], timeout=90) as response, staged.open("wb") as output:
                shutil.copyfileobj(response, output)
            if sha256(staged.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError(f"Published PDF revision differs from {spec_path.name}. Check the source.")
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)
    elif sha256(destination.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"Existing PDF differs from {spec_path.name}. File left untouched: {destination}")
    return destination


if __name__ == "__main__":
    for language in ("zh", "en"):
        print("Verified", prepare(language))
