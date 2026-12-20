"""Reproduce the pre-change and current local retrieval pipelines on a fixed corpus."""
import argparse
import json
from pathlib import Path
from statistics import fmean
from uuid import uuid4

from langchain_chroma import Chroma

from model.factory import embed_model
from rag.crag import POLICY, evaluate_documents
from utils.config_handler import chroma_conf
from utils.reranker import RerankerService
from utils.retrieval_utils import multi_query_retrieve


ROOT = Path(__file__).parent


def load_dataset():
    corpus = json.loads((ROOT / "corpus.json").read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in
             (ROOT / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    for case in cases:
        if set(case["relevant"]) - corpus.keys():
            raise ValueError(f"Unknown source in {case['id']}")
        if bool(case.get("history")) != bool(case.get("standalone")):
            raise ValueError(f"Missing follow-up replay in {case['id']}")
    return corpus, cases


def baseline(docs, queries, reranker):
    """300b5b8 selected by best pair and preserved retrieval order."""
    texts = [doc.page_content for doc in docs]
    best = max(reranker.crag_max_score(query, texts) for query in queries)
    if best > 0.7:
        return docs, "Correct"
    if best >= 0.3:
        return docs[:2], "Ambiguous"
    return [], "Incorrect"


def summarize(rows):
    answerable = [row for row in rows if row["relevant"]]
    negatives = [row for row in rows if not row["relevant"]]
    followups = [row for row in answerable if row["followup"]]

    def recall(row, field, k=None):
        gold = set(row["relevant"])
        return len(gold.intersection(row[field][:k])) / len(gold)

    def reciprocal_rank(row):
        return next((1 / rank for rank, key in enumerate(row["selected"], 1)
                     if key in row["relevant"]), 0.0)

    def mean(values):
        items = list(values)
        return fmean(items) if items else None

    relevant_kept = sum(len(set(r["relevant"]).intersection(r["selected"])) for r in rows)
    total_kept = sum(len(r["selected"]) for r in rows)
    return {
        "candidate_recall": mean(recall(r, "candidates") for r in answerable),
        "recall@2": mean(recall(r, "selected", 2) for r in answerable),
        "mrr": mean(reciprocal_rank(r) for r in answerable),
        "context_precision": relevant_kept / total_kept if total_kept else 0.0,
        "followup_hit@1": mean(reciprocal_rank(r) == 1 for r in followups),
        "empty_on_unanswerable": mean(not r["selected"] for r in negatives),
        "web_routes": sum(r["decision"] != "Correct" for r in rows),
    }


def compare():
    corpus, cases = load_dataset()
    store = Chroma.from_texts(
        list(corpus.values()), embedding=embed_model, ids=list(corpus),
        metadatas=[{"source": key} for key in corpus], collection_name=f"eval-{uuid4().hex}",
    )
    reranker = RerankerService()
    variants = {"300b5b8": [], "rerank_only": [], "current": []}
    try:
        for case in cases:
            old_queries = [case["query"], case["expansion"]]
            old_docs = multi_query_retrieve(store, old_queries, k_per_query=2)
            for variant, rows in variants.items():
                docs, queries = old_docs, old_queries
                if variant == "current":
                    queries = [case.get("standalone", case["query"]), case["expansion"]]
                    docs = multi_query_retrieve(store, queries, k_per_query=chroma_conf["k"])
                if variant == "300b5b8":
                    kept, decision = baseline(docs, queries, reranker)
                else:
                    result = evaluate_documents(docs, queries, reranker)
                    kept, decision = result.documents, result.decision
                rows.append({
                    "id": case["id"], "relevant": case["relevant"], "followup": "history" in case,
                    "candidates": [d.metadata["source"] for d in docs],
                    "selected": [d.metadata["source"] for d in kept], "decision": decision,
                })
    finally:
        store.delete_collection()
    return {
        "k_per_query": chroma_conf["k"], "policy": POLICY.model_dump(),
        "metrics": {key: summarize(rows) for key, rows in variants.items()},
        "cases": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save metrics and per-case source IDs as JSON")
    args = parser.parse_args()
    report = compare()
    print(json.dumps(report["metrics"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
