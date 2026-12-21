"""Paired PDF page retrieval evaluation. Local models only. No generation or query expansion."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rag.crag import POLICY, evaluate_documents
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf
from utils.reranker import RerankerService
from utils.retrieval_utils import multi_query_retrieve


def compare(language, retriever="siglip2"):
    spec = json.loads(Path(__file__).with_name(f"pdf_{language}.json").read_text(encoding="utf-8"))
    source = Path("output/pdf") / spec["file"]
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError("Unexpected PDF revision")
    root = Path(".rag/pdf-eval/index") / digest
    k = chroma_conf["k"]
    rows = []
    # Force local-only indexing even if the app uses eager API descriptions.
    with TemporaryDirectory(prefix="visual-retrieval-") as work, patch.dict(
        os.environ, RAG_PDF_VISION="on_demand", RAG_VISUAL_RETRIEVER=retriever
    ):
        shutil.copyfile(source, Path(work) / source.name)
        config = dict(chroma_conf, data_path=work, persist_directory=str(root.resolve()))
        store = VectorStoreService(config=config)
        visual = store.visual_index
        print(f"Encoded {len(visual.pages)} distinct rendered pages", flush=True)
        reranker = RerankerService()
        for case in spec["cases"]:
            queries = [case["query"]]
            row = {"id": case["id"], "target": case["pages"]}
            for mode, index in [("text", None), ("hybrid", visual)]:
                docs = multi_query_retrieve(store.vector_store, queries, k, visual_index=index)
                result = evaluate_documents(docs, queries, reranker)
                row[mode] = [d.metadata["page"] + 1 for d in result.documents]
                if index:
                    ranked = sorted({(d.metadata["visual_rank"], d.metadata["page"] + 1)
                                     for d in docs if "visual_rank" in d.metadata})
                    if not ranked:
                        raise RuntimeError("No visual results. Check the visual encoder.")
                    row["visual"] = [p for _, p in ranked][:POLICY.keep_top_k]
            rows.append(row)
            print(row, flush=True)
    return {"pdf_sha256": digest, "model": visual.encoder.name, "revision": visual.encoder.revision,
            "indexed_images": len(visual.pages), "k": k, "keep": POLICY.keep_top_k, "cases": rows,
            "hits": {mode: sum(bool(set(r["target"]) & set(r[mode])) for r in rows)
                     for mode in ["text", "visual", "hybrid"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["zh", "en"])
    parser.add_argument("--retriever", choices=["siglip2", "colpali"], default="siglip2")
    args = parser.parse_args()
    report = compare(args.language, args.retriever)
    path = Path(".rag/pdf-eval") / f"retrieval-{args.retriever}-{args.language}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(report["hits"], path)
