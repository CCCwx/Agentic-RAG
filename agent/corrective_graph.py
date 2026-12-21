"""
Robust Agentic RAG v2.0 workflow implemented with LangGraph.
Stages: routing, retrieval, web augmentation, drafting, claim verification and utility.
"""
from typing import TypedDict, List, Literal
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from model.factory import chat_model
from rag.vector_store import VectorStoreService
from rag.crag import DocumentScore, evaluate_documents
from rag.evidence import (
    Evidence, collect_evidence, evidence_json, location, read_visual_evidence, render_verified, with_sources,
)
from rag.verification import generate_claims, verify_claims
from rag.query import contextualize, search_queries
from utils.config_handler import chroma_conf
from utils.prompt_loader import (
    load_intent_routing_prompt,
    load_generation_prompt,
    load_utility_check_prompt,
)
from utils.reranker import RerankerService
from utils.similarity import query_similarity
from utils.knowledge_refinement import refine_evidence
from utils.retrieval_utils import multi_query_retrieve
from agent.agent_tool.web_search import web_search
from schema.schema import IntentResponse, UtilityResponse
from utils.logger_handler import logger
from utils.structured_call import invoke_structured_with_retry
import sys

# --- State ---
class RAGState(TypedDict, total=False):
    chat_history: str  # 多轮对话历史（格式化为字符串），用于意图路由与生成
    query: str
    standalone_query: str
    query_list: List[str]  # standalone question and optional expansion
    document_scores: List[DocumentScore]
    intent: str #对用于意图的分类
    documents: List[Document] #stage1的从向量数据库检索到的原始文档列表
    refined_context: str # 
    crag_score: float # reranker算出来的分
    crag_decision: Literal["Correct", "Ambiguous", "Incorrect"]
    need_web_search: bool
    web_results: List[Document]
    answer: str
    evidence: list[Evidence]
    claims: list[str]
    claim_checks: list[dict]
    verification_history: list[dict]
    feedback: list[dict]
    sources: list[dict]
    verification_retries: int
    supplemented: bool
    missing_query: str
    overall_generate_counter: int
    rewritten_query_1: str 
    rewritten_query_2: str
    query_sim: float #查询相似度
    utility: str #
    final_answer: str
    next_stage: str #在条件边（Conditional Edge）中使用的字符串


# --- Constants ---
QUERY_SIM_THRESHOLD = 0.9
MAX_VERIFICATION_RETRIES = 2
MAX_OVERALL_GENERATE = 2
VERIFICATION_FAILED = "本次未能完成原文核验，暂不提供未经确认的答案。"
INSUFFICIENT_EVIDENCE = "现有资料不足以验证答案，请补充可靠资料或进一步说明问题。"
UNRESOLVED = "暂时无法可靠地回答这个问题，请补充信息或换一种问法。"

# 工作流阶段标签（用于实时进度展示）
STAGE_LABELS = {
    "stage1_routing": "阶段1：意图路由 (Pre-Retrieval & Routing)",
    "stage1_prepare_queries": "阶段1：问题补全与检索扩展",
    "stage2_retrieve": "阶段2：检索 (Retrieval)",
    "stage2_evaluate_crag": "阶段2：CRAG 评估 (Evaluator)",
    "stage3_web_search": "阶段3：网络搜索 (Web Search)",
    "stage4_generate": "阶段4：生成 (Generation)",
    "stage5_verify_claims": "阶段5：逐项核验事实与原文",
    "stage5_supplement": "阶段5：补查本地证据",
    "stage5_utility_check": "阶段5：效用评估 (Utility Check)",
}


def _print_stage_debug(node_name: str, update: dict) -> None:
    """将各阶段关键信息打印到终端，便于排查 CRAG/重写/分数 等逻辑。"""
    out = sys.stdout
    if not isinstance(update, dict):
        return
    if node_name == "stage1_routing":
        out.write("\n[终端] === 阶段1 输出 ===\n")
        out.write(f"  intent: {update.get('intent', '')}\n")
        out.flush()
    elif node_name == "stage1_prepare_queries":
        out.write(f"  query_list: {update.get('query_list', [])}\n")
        out.write(f"  rewrite_query_1: {update.get('rewritten_query_1', '')}\n")
        out.flush()
    elif node_name == "stage2_retrieve":
        docs = update.get("documents", [])
        out.write("\n[终端] === 阶段2 检索输出 ===\n")
        out.write(f"  检索文档数: {len(docs)}\n")
        out.flush()
    elif node_name == "stage2_evaluate_crag":
        out.write("\n[终端] === 阶段2 CRAG 评估输出 ===\n")
        out.write(f"  crag_score: {update.get('crag_score', 0)}\n")
        out.write(f"  crag_decision: {update.get('crag_decision', '')}\n")
        for row in update.get("document_scores", []):
            out.write(f"  candidate {row['candidate_index']} score={row['score']:.3f} kept={row['selected']}\n")
        out.write(f"  need_web_search: {update.get('need_web_search', False)}\n")
        out.flush()
    elif node_name == "stage5_verify_claims":
        history = update.get("verification_history", [])
        if history:
            verdicts = [row["verdict"] for row in history[-1]["checks"]]
            out.write(f"  claim verdicts: {verdicts}\n")
            out.flush()
    elif node_name == "stage5_utility_check":
        out.write("\n[终端] === 阶段5 效用评估输出 ===\n")
        out.write(f"  utility: {update.get('utility', '')}\n")
        if update.get("rewritten_query_2"):
            out.write(f"  rewrite_query_2: {update.get('rewritten_query_2', '')}\n")
        if "query_sim" in update:
            out.write(f"  query_sim (rew1 vs rew2): {update.get('query_sim')}\n")
        out.flush()


# --- Shared services (lazy) ---
_vector_store: VectorStoreService | None = None
_reranker: RerankerService | None = None


def _get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreService()
    return _vector_store


def _get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = RerankerService()
    return _reranker


def _format_chat_history(messages: list) -> str:
    """将 [{role, content}, ...] 格式化为字符串，供意图路由与生成使用。"""
    if not messages:
        return "(No chat history.)"
    lines = []
    for m in messages:
        role = (m.get("role") or "user").strip()
        content = (m.get("content") or "").strip()
        if role == "assistant" and content.startswith("▶"):
            content = content.partition("--- 回答 ---")[2].strip() or content
        if not content:
            continue
        label = "user" if role == "user" else "AI Assistant"
        lines.append(f"{label}: {content}")
    return "\n".join(lines) if lines else "(No chat history.)"


# --- Stage 1: Pre-Retrieval & Routing ---
def stage1_routing(state: RAGState) -> RAGState:
    query = state["query"]
    chat_history = state.get("chat_history") or "(No chat history.)"
    prompt_text = load_intent_routing_prompt()
    prompt = PromptTemplate.from_template(prompt_text)
    inputs = {"query": query, "chat_history": chat_history}

    def _intent_fallback() -> IntentResponse:
        raw = (prompt | chat_model | StrOutputParser()).invoke(inputs) or ""
        label = raw.strip()
        if label.startswith("{"):
            try:
                return IntentResponse.model_validate_json(label)
            except ValueError:
                pass
        # An ambiguous fallback mentioning both labels must not bypass verification.
        return IntentResponse(response="No Retrieval" if label == "No Retrieval" else "Retrieval Needed")

    result = invoke_structured_with_retry(
        prompt=prompt,
        model=chat_model,
        schema=IntentResponse,
        inputs=inputs,
        retries=1,
        fallback=_intent_fallback,
    )
    intent = result.response if result else "Retrieval Needed"
    if intent == "No Retrieval":
        return {
            **state,
            "intent": intent,
            "query_list": [query],
            "documents": [],
            "refined_context": "",
            "next_stage": "generate",
        }
    return {**state, "intent": intent, "next_stage": "prepare_queries"}


def stage1_prepare_queries(state: RAGState) -> RAGState:
    """Keep the original question for the user-facing answer."""
    standalone = contextualize(state["query"], state.get("chat_history", ""), chat_model)
    queries = search_queries(standalone, chat_model)
    return {
        "standalone_query": standalone,
        "query_list": queries,
        "rewritten_query_1": queries[-1],
        "next_stage": "retrieve",
    }


# --- Stage 2: Retrieval & CRAG Evaluator ---
def stage2_retrieve(state: RAGState) -> RAGState:
    vs = _get_vector_store()
    docs = multi_query_retrieve(vs.vector_store, state["query_list"], k_per_query=chroma_conf["k"],
                                visual_index=vs.visual_index)
    return {
        "documents": docs, "document_scores": [], "web_results": [], "evidence": [],
        "refined_context": "", "next_stage": "evaluate_crag",
    }


def stage2_evaluate_crag(state: RAGState) -> RAGState:
    result = evaluate_documents(state["documents"], state["query_list"], _get_reranker())
    scores = [row["score"] for row in result.ranking if row["selected"]]
    explicit = any(row["locator_match"] and row["selected"] for row in result.ranking)
    need_web = result.decision != "Correct" and not explicit
    return {
        "documents": result.documents,
        "document_scores": result.ranking,
        "evidence": collect_evidence(result.documents, scores=scores),
        "crag_score": result.score,
        "crag_decision": result.decision,
        "need_web_search": need_web,
        "next_stage": "web_search" if need_web else "generate",
    }


def stage3_web_search(state: RAGState) -> RAGState:
    """Merge distinct original sources on initial lookup and utility retries."""
    results = web_search(state["query_list"])
    evidence = collect_evidence(results, web=True, previous=state["evidence"])
    if not evidence:
        return {**_abstain(), "need_web_search": False, "web_results": []}
    return {
        "web_results": results, "evidence": evidence,
        "need_web_search": False, "next_stage": "generate",
    }


def _abstain(message: str = INSUFFICIENT_EVIDENCE) -> RAGState:
    return {
        "answer": "", "claims": [], "claim_checks": [], "sources": [],
        "final_answer": message, "next_stage": "end",
    }


def stage4_generate(state: RAGState) -> RAGState:
    query = state["query"]
    history = state.get("chat_history") or "(No chat history.)"
    if state["intent"] == "No Retrieval":
        chain = PromptTemplate.from_template(load_generation_prompt()) | chat_model | StrOutputParser()
        answer = chain.invoke({"query": query, "chat_history": history, "context": "(No reference documents.)"})
        return {"answer": answer, "next_stage": "utility_check"}

    standalone = state["standalone_query"]
    evidence = read_visual_evidence(standalone, state["evidence"], chat_model)
    if not evidence:
        return _abstain()
    feedback = state.get("feedback", [])
    # A revision must see the originals even if the extraction omitted a qualification.
    structured = any(e["content_type"] in {"table", "figure", "visual", "ocr"} for e in evidence)
    context = evidence_json(evidence) if feedback or structured else refine_evidence(standalone, evidence, chat_model)
    try:
        claims = generate_claims(query, standalone, history, context, feedback, chat_model)
    except Exception as exc:
        logger.warning("Draft generation failed (%s)", type(exc).__name__)
        return _abstain(UNRESOLVED)
    if not claims:
        return _abstain()
    return {
        "evidence": evidence, "refined_context": context, "claims": claims, "claim_checks": [], "sources": [],
        "answer": "\n".join(claims), "next_stage": "verify",
    }


def stage5_verify_claims(state: RAGState) -> RAGState:
    try:
        checks, missing = verify_claims(
            state["standalone_query"], state["claims"], state["evidence"], chat_model,
        )
    except Exception as exc:
        logger.warning("Claim verification failed (%s)", type(exc).__name__)
        return _abstain(VERIFICATION_FAILED)

    history = [*state["verification_history"], {
        "checks": checks,
        "sources": {item["evidence_id"]: location(item) for item in state["evidence"]},
    }]
    failed = [row for row in checks if row["verdict"] != "SUPPORTED"]
    if not failed:
        return {
            "claim_checks": checks, "verification_history": history,
            "feedback": [], "next_stage": "utility_check",
        }
    retries = state["verification_retries"]
    if retries >= MAX_VERIFICATION_RETRIES:
        return {**_abstain(), "verification_history": history}
    needs_info = any(row["verdict"] == "NOT_ENOUGH_INFO" for row in failed)
    supplement = needs_info and not state["supplemented"]
    return {
        "verification_history": history, "claim_checks": checks, "feedback": checks,
        "verification_retries": retries + 1, "missing_query": missing,
        "answer": "", "next_stage": "supplement" if supplement else "generate",
    }


def stage5_supplement(state: RAGState) -> RAGState:
    """Only search locally for missing facts. Never send rejected drafts to the web."""
    query = state["standalone_query"]
    queries = [query]
    if state["missing_query"] and state["missing_query"] != query:
        queries.append(state["missing_query"])
    try:
        vs = _get_vector_store()
        candidates = multi_query_retrieve(vs.vector_store, queries, k_per_query=chroma_conf["k"] * 2,
                                           visual_index=vs.visual_index)
        # Previously selected chunks must not occupy the limited new evidence slots.
        known = {(item["document_id"], item["text"]) for item in state["evidence"]
                 if item["kind"] == "local"}
        fresh = [doc for doc in candidates if (doc.id, doc.page_content.strip()) not in known]
        # Keep the question's model/version in the primary query while targeting the gap.
        focused = [" ".join(queries), query] if len(queries) > 1 else queries
        result = evaluate_documents(fresh, focused, _get_reranker())
        scores = [row["score"] for row in result.ranking if row["selected"]]
        evidence = collect_evidence(result.documents, scores=scores, previous=state["evidence"])
    except Exception as exc:
        logger.warning("Supplementary retrieval failed (%s)", type(exc).__name__)
        evidence = state["evidence"]
    return {"evidence": evidence, "supplemented": True, "next_stage": "generate"}


# --- Stage 5: Utility Check ---
def stage5_utility_check(state: RAGState) -> RAGState:
    query = state.get("standalone_query") or state["query"]
    answer = state["answer"]
    prompt_text = load_utility_check_prompt()
    prompt = PromptTemplate.from_template(prompt_text)

    inputs = {"query": query, "answer": answer}

    def _utility_fallback() -> UtilityResponse:
        raw = (prompt | chat_model | StrOutputParser()).invoke(inputs) or ""
        label = raw.strip()
        if label.startswith("{"):
            try:
                return UtilityResponse.model_validate_json(label)
            except ValueError:
                pass
        return UtilityResponse(response="Useful" if label == "Useful" else "Not Useful")

    util_result = invoke_structured_with_retry(
        prompt=prompt,
        model=chat_model,
        schema=UtilityResponse,
        inputs=inputs,
        retries=1,
        fallback=_utility_fallback,
    )
    utility = "Useful" if (util_result.response or "").strip() == "Useful" else "Not Useful"

    overall = state.get("overall_generate_counter", 0)
    if utility == "Useful":
        if state["intent"] == "No Retrieval":
            return {"utility": utility, "final_answer": answer, "sources": [], "next_stage": "end"}
        try:
            cited, sources = render_verified(state["claims"], state["claim_checks"], state["evidence"])
        except ValueError:
            return _abstain(VERIFICATION_FAILED)
        return {"utility": utility, "final_answer": cited, "sources": sources, "next_stage": "end"}
    if state["intent"] == "No Retrieval" or overall >= MAX_OVERALL_GENERATE:
        return {**_abstain(UNRESOLVED), "utility": utility}
    query_list = search_queries(query, chat_model)
    rew2 = query_list[-1]
    sim = query_similarity(state["rewritten_query_1"], rew2)
    return {
        "utility": utility, "rewritten_query_1": rew2, "rewritten_query_2": rew2,
        "query_sim": sim, "overall_generate_counter": overall + 1, "query_list": query_list,
        "answer": "", "claim_checks": [], "claims": [], "feedback": [],
        "next_stage": "web_search" if sim >= QUERY_SIM_THRESHOLD else "retrieve",
    }


def build_rag_graph():
    workflow = StateGraph(RAGState)
    for node in (
        stage1_routing, stage1_prepare_queries, stage2_retrieve, stage2_evaluate_crag,
        stage3_web_search, stage4_generate, stage5_verify_claims, stage5_supplement,
        stage5_utility_check,
    ):
        workflow.add_node(node.__name__, node)

    workflow.set_entry_point("stage1_routing")
    workflow.add_edge("stage1_prepare_queries", "stage2_retrieve")
    workflow.add_edge("stage2_retrieve", "stage2_evaluate_crag")
    workflow.add_edge("stage5_supplement", "stage4_generate")

    def route(state: RAGState):
        return state["next_stage"]

    destinations = {
        "prepare_queries": "stage1_prepare_queries", "retrieve": "stage2_retrieve",
        "web_search": "stage3_web_search", "generate": "stage4_generate",
        "verify": "stage5_verify_claims", "supplement": "stage5_supplement",
        "utility_check": "stage5_utility_check", "end": END,
    }
    for node, choices in {
        "stage1_routing": ("prepare_queries", "generate"),
        "stage2_evaluate_crag": ("web_search", "generate"),
        "stage3_web_search": ("generate", "end"),
        "stage4_generate": ("verify", "utility_check", "end"),
        "stage5_verify_claims": ("generate", "supplement", "utility_check", "end"),
        "stage5_utility_check": ("retrieve", "web_search", "end"),
    }.items():
        workflow.add_conditional_edges(node, route, {key: destinations[key] for key in choices})
    return workflow.compile(checkpointer=MemorySaver())


def run_rag(
    query: str,
    thread_id: str | None = None,
    chat_history: list | None = None,
) -> str:
    graph = build_rag_graph()
    config = {"configurable": {"thread_id": thread_id or "default"}}
    history_str = _format_chat_history(chat_history or [])
    final_state = graph.invoke(_initial_state(query, chat_history=history_str), config=config)
    return with_sources(final_state.get("final_answer") or UNRESOLVED, final_state.get("sources", []))


def run_rag_events(query: str, thread_id: str | None = None, chat_history: list | None = None):
    """Expose progress and a single final result, never raw graph updates or rejected drafts."""
    graph = build_rag_graph()
    config = {"configurable": {"thread_id": thread_id or "default"}}
    initial = _initial_state(query, _format_chat_history(chat_history or []))
    try:
        for chunk in graph.stream(initial, config=config, stream_mode="updates"):
            for name, update in chunk.items():
                _print_stage_debug(name, update)
                yield {"type": "progress", "label": STAGE_LABELS.get(name, name)}
        values = graph.get_state(config).values
    except Exception as exc:
        logger.error("RAG execution failed (%s)", type(exc).__name__)
        values = _abstain(UNRESOLVED)
    answer = values.get("final_answer") or UNRESOLVED
    sources = values.get("sources", [])
    history_text = "\n".join(values["claims"]) if sources else answer
    yield {"type": "final", "answer": answer, "sources": sources, "history_text": history_text}


def run_rag_stream(query: str, thread_id: str | None = None, chat_history: list | None = None):
    """Compatibility text stream for clients outside Streamlit."""
    for event in run_rag_events(query, thread_id, chat_history):
        if event["type"] == "progress":
            yield f"▶ {event['label']}\n"
        else:
            yield "\n--- 回答 ---\n\n"
            yield with_sources(event["answer"], event["sources"])


def _initial_state(query: str, chat_history: str = "") -> RAGState:
    return {
        "query": query,
        "standalone_query": query,
        "chat_history": chat_history or "(无)",
        "document_scores": [],
        "query_list": [],
        "intent": "",
        "documents": [],
        "refined_context": "",
        "crag_score": 0.0,
        "crag_decision": "Incorrect",
        "need_web_search": False,
        "web_results": [],
        "answer": "",
        "evidence": [],
        "claims": [],
        "claim_checks": [],
        "verification_history": [],
        "feedback": [],
        "sources": [],
        "verification_retries": 0,
        "supplemented": False,
        "missing_query": "",
        "overall_generate_counter": 0,
        "rewritten_query_1": "",
        "rewritten_query_2": "",
        "query_sim": 0.0,
        "utility": "",
        "final_answer": "",
        "next_stage": "",
    }


if __name__ == "__main__":
    out = run_rag("小户型适合哪些扫地机器人")
    print(out)
