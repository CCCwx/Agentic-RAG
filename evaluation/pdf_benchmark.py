"""Run the current graph against one public PDF without web or application data."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock, local
import time
from unittest.mock import patch

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent import corrective_graph as graph
from model.codex_cli import CodexChat
from model.compatible import CompatibleChat
from rag.evidence import collect_evidence
from rag.pdf_ingestion import pdf_chunks
from rag.vision import read_note
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf, rag_conf


def page(item):
    value = item.get("page")
    return value + 1 if isinstance(value, int) else None


def extract_chunks(spec, source, destination):
    from utils.file_handler import pdf_loader

    meta = json.loads((destination / "run.json").read_text(encoding="utf-8"))
    if meta["sha256"] != spec["sha256"] or hashlib.sha256(source.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("PDF revision does not match the recorded run.")
    splitter = RecursiveCharacterTextSplitter(**{
        k: meta["index"][k] for k in ("chunk_size", "chunk_overlap", "separators")
    })
    if "pdf_vision" in meta:
        # Audit must never make a provider call, even for an eagerly indexed run.
        mode = "on_demand" if meta["pdf_vision"] == "index" else meta["pdf_vision"]
        chunks = pdf_chunks(source, splitter, meta["index"]["chunk_size"], mode)
    else:
        chunks = splitter.split_documents(pdf_loader(str(source)))
    if len(chunks) != meta["chunks"]:
        raise ValueError("The extracted chunks changed since this run.")
    return chunks


def replay(spec, source, destination, case, numbers):
    """One diagnostic pass on original chunks, outside the scored retrieval run."""
    chunks = extract_chunks(spec, source, destination)
    docs = []
    for number in numbers:
        if not 1 <= number <= len(chunks):
            raise ValueError("Chunk numbers are one-based.")
        doc = chunks[number - 1]
        doc.metadata.update(source=source.name, chunk_index=number - 1)
        key = [source.name, doc.metadata["page"], number - 1, doc.page_content]
        doc.id = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()
        docs.append(doc)
    state = graph._initial_state(case["query"])
    state.update(intent="Retrieval Needed", evidence=collect_evidence(docs))
    for stage in (graph.stage4_generate, graph.stage5_verify_claims, graph.stage5_utility_check):
        state.update(stage(state))
        if state["next_stage"] not in {"verify", "utility_check"}:
            break
    result = {"id": case["id"], "chunks": numbers, "next_stage": state["next_stage"],
              "answer": state["final_answer"], "sources": state["sources"],
              "history": state["verification_history"]}
    path = destination / ("replay-" + case["id"] + ".json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(case["id"], numbers, result["next_stage"], result["answer"])


def audit(spec, source, destination, cases):
    """Re-extract the cited passages independently. Page hits are not accuracy labels."""
    chunks = extract_chunks(spec, source, destination)
    hits = returned = count = refs = cited = visuals = 0
    for case in cases:
        result = json.loads((destination / (case["id"] + ".json")).read_text(encoding="utf-8"))
        if result["query"] != case["query"] or result["status"] == "error":
            raise ValueError(f"Stale or failed case {case['id']}")
        if result["status"] == "answered" and not result["sources"]:
            raise ValueError(f"Uncited answer in {case['id']}")
        for ref in result["sources"]:
            i = ref["chunk_index"]
            if not isinstance(i, int) or not 0 <= i < len(chunks):
                raise ValueError("Invalid chunk number")
            doc = chunks[i]
            text = doc.metadata.get("caption", doc.page_content)
            if ref.get("content_type") == "visual":
                if doc.metadata.get("image_id") != ref["image_id"]:
                    raise ValueError("Rendered page mismatch")
                text = read_note(ref["observation_id"], ref["image_id"])
                visuals += 1
            if (ref["source"] != source.name or ref["kind"] != "local" or
                    page(doc.metadata) != page(ref) or not ref["quote"] or ref["quote"] not in text or
                    f"【{ref['number']}】" not in result["answer"]):
                raise ValueError(f"Invalid citation in {case['id']}")
            refs += 1
        first = result["searches"][0]["ranked"] if result["searches"] else []
        selected = [r["page"] for r in first if r["selected"]]
        citations = {page(ref) for ref in result["sources"]}
        if not case["id"].startswith("N"):
            count += 1
            hits += bool(set(case["pages"]).intersection(selected))
            returned += result["status"] == "answered"
            cited += bool(citations.intersection(case["pages"]))
        print(case["id"], result["status"], "first selection", selected, "citations", sorted(citations))
    print(f"Answerable cases: {count}, first selection hit: {hits}, returned: {returned}, "
          f"target page cited: {cited}, text/table references: {refs-visuals}, image readings: {visuals}")


def run_case(case_id, query):
    started = time.monotonic()
    workflow = graph.build_rag_graph()
    config = {"configurable": {"thread_id": case_id}, "recursion_limit": 40}
    record = {"id": case_id, "query": query, "nodes": [], "calls": [], "searches": [],
              "evidence_pages": [], "web_requests": 0}
    current.calls = record["calls"]
    candidates = []
    try:
        for event in workflow.stream(graph._initial_state(query), config, stream_mode="updates"):
            for name, delta in event.items():
                record["nodes"].append(name)
                if name == "stage2_retrieve":
                    candidates = delta["documents"]
                if name == "stage2_evaluate_crag":
                    record["searches"].append({
                        "decision": delta["crag_decision"],
                        "ranked": [{"page": page(candidates[row["candidate_index"]].metadata),
                                    "content_type": candidates[row["candidate_index"]].metadata.get("content_type", "text"),
                                    "chunk_index": row["chunk_index"],
                                    "visual_rank": row["visual_rank"], "fusion_score": row["fusion_score"],
                                    "selected": row["selected"], "score": round(row["score"], 4)}
                                   for row in delta["document_scores"]],
                    })
                if name == "stage3_web_search":
                    record["web_requests"] += 1
                if "evidence" in delta:
                    record["evidence_pages"].extend(page(e) for e in delta["evidence"])
        state = workflow.get_state(config).values
        answer = state["final_answer"]
        status = {
            graph.INSUFFICIENT_EVIDENCE: "insufficient",
            graph.UNRESOLVED: "unresolved",
            graph.VERIFICATION_FAILED: "verification_failed",
        }.get(answer, "answered")
        record.update(status=status, answer=answer, sources=state["sources"],
                      history=state["verification_history"], intent=state["intent"],
                      queries=state["query_list"])
    except Exception as exc:
        record.update(status="error", error=type(exc).__name__)
    record["evidence_pages"] = sorted(set(record["evidence_pages"]) - {None})
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


current = local()


def benchmark(spec, source, destination, jobs, cases):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError("Unexpected PDF revision. Check the source and gold pages.")
    destination.mkdir(parents=True, exist_ok=True)

    def observe(complete):
        def observed_call(model, prompt, schema=None, **kwargs):
            entry = {"schema": schema.__name__ if schema else "text",
                     "images": len(kwargs.get("images", ())), "provider": type(model).__name__}
            current.calls.append(entry)
            try:
                return complete(model, prompt, schema, **kwargs)
            except Exception as exc:
                entry["error"] = type(exc).__name__
                raise
        return observed_call

    with TemporaryDirectory(prefix="pdf-evaluation-") as work:
        data = Path(work) / "data"
        data.mkdir()
        shutil.copyfile(source, data / source.name)
        index_dir = Path(".rag/pdf-eval/index") / digest
        settings = dict(chroma_conf, data_path=str(data), persist_directory=str(index_dir.resolve()))
        service = VectorStoreService(config=settings)
        reranker = graph._get_reranker()
        score = reranker.compute_scores
        lock = Lock()

        def serialized_scores(*args, **kwargs):
            with lock:
                return score(*args, **kwargs)

        meta = {"source": spec["url"], "sha256": digest,
                "chunks": len(service.vector_store.get(include=[])["ids"]),
                "provider": type(graph.chat_model).__name__,
                "model": getattr(graph.chat_model, "model", None) or "provider default",
                "jobs": jobs, "pdf_vision": service.vision_mode,
                "visual_retriever": service.visual_index.encoder.name if service.visual_index else None,
                "retrieval": rag_conf["retrieval"], "web": False,
                "index": {key: chroma_conf[key] for key in ("chunk_size", "chunk_overlap", "k", "separators")}}
        (destination / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Indexed", source.name, meta["chunks"], "chunks", flush=True)
        with (patch.object(graph, "_get_vector_store", lambda: service),
              patch.object(graph, "web_search", lambda queries: []),
              patch.object(CodexChat, "_complete", observe(CodexChat._complete)),
              patch.object(CompatibleChat, "_complete", observe(CompatibleChat._complete)),
              patch.object(reranker, "compute_scores", serialized_scores),
              ThreadPoolExecutor(max_workers=jobs) as workers):
            tasks = [workers.submit(run_case, case["id"], case["query"]) for case in cases]
            for future in as_completed(tasks):
                result = future.result()
                path = destination / (result["id"] + ".json")
                path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                print(result["id"], result["status"], result["evidence_pages"],
                      len(result["calls"]), result["seconds"], result.get("answer", "")[:150], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=["zh", "en"])
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--cases", nargs="+", help="Only run these IDs")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Check saved results offline against the PDF")
    mode.add_argument("--replay-chunks", type=int, nargs="+", help="Run one case on these one-based chunks")
    args = parser.parse_args()
    spec_path = Path(__file__).with_name(f"pdf_{args.language}.json")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    source = Path("output/pdf") / spec["file"]
    out = args.output or Path(".rag/pdf-eval/multimodal") / args.language
    cases = [c for c in spec["cases"] if not args.cases or c["id"] in args.cases]
    if args.cases and set(args.cases) != {c["id"] for c in cases}:
        parser.error("Unknown case ID")
    if args.audit:
        audit(spec, source, out, cases)
    elif args.replay_chunks:
        if len(cases) != 1:
            parser.error("Replay requires one ID in --cases")
        replay(spec, source, out, cases[0], args.replay_chunks)
    else:
        benchmark(spec, source, out, args.jobs, cases)


if __name__ == "__main__":
    main()
