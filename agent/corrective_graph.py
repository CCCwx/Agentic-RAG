"""
Robust Agentic RAG v2.0 workflow implemented with LangGraph.
Stages: 1 Pre-Retrieval & Routing -> 2 Retrieval & CRAG -> 3 Web Search -> 4 Generation -> 5 Reflection (Support + Utility).
"""
from typing import TypedDict, List, Literal
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from model.factory import chat_model
from rag.vector_store import VectorStoreService
from utils.prompt_loader import (
    load_intent_routing_prompt,
    load_query_expansion_prompt,
    load_generation_prompt,
    load_utility_check_prompt,
)
from utils.reranker import RerankerService
from utils.similarity import query_similarity
from utils.knowledge_refinement import refine_documents
from utils.retrieval_utils import multi_query_retrieve
from agent.agent_tool.web_search import web_search
from schema.schema import IntentResponse, ExpandedQueriesResponse, UtilityResponse
from utils.logger_handler import logger
from utils.structured_call import invoke_structured_with_retry
import json
import sys

# --- State ---
class RAGState(TypedDict, total=False):
    chat_history: str  # 多轮对话历史（格式化为字符串），用于意图路由与生成
    query: str
    query_list: List[str] #初始query + rewrite query
    intent: str #对用于意图的分类
    documents: List[Document] #stage1的从向量数据库检索到的原始文档列表
    refined_context: str # 
    crag_score: float # reranker算出来的分
    crag_decision: Literal["Correct", "Ambiguous", "Incorrect"]
    need_web_search: bool
    web_results: List[Document]
    answer: str
    support_scores: List[float] #记录了每个文档对 answer 的支撑程度
    halluci_generate_counter: int
    overall_generate_counter: int
    rewritten_query_1: str 
    rewritten_query_2: str
    query_sim: float #查询相似度
    utility: str #
    final_answer: str
    next_stage: str #在条件边（Conditional Edge）中使用的字符串


# --- Constants ---
CRAG_CORRECT_THRESHOLD = 0.7
CRAG_AMBIGUOUS_THRESHOLD = 0.3
SUPPORT_THRESHOLD = 0.3
QUERY_SIM_THRESHOLD = 0.9
MAX_HALLUCI_GENERATE = 2
MAX_OVERALL_GENERATE = 2
INSUFFICIENT_EVIDENCE = "现有资料不足以验证答案，请补充可靠资料或进一步说明问题。"
UNRESOLVED = "暂时无法可靠地回答这个问题，请补充信息或换一种问法。"

# 工作流阶段标签（用于实时进度展示）
STAGE_LABELS = {
    "stage1_routing": "阶段1：意图路由 (Pre-Retrieval & Routing)",
    "stage2_retrieve": "阶段2：检索 (Retrieval)",
    "stage2_evaluate_crag": "阶段2：CRAG 评估 (Evaluator)",
    "stage3_web_search": "阶段3：网络搜索 (Web Search)",
    "stage4_generate": "阶段4：生成 (Generation)",
    "stage5_support_check": "阶段5：幻觉检测 (Support Check)",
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
        out.write(f"  need_web_search: {update.get('need_web_search', False)}\n")
        out.flush()
    elif node_name == "stage5_support_check":
        scores = update.get("support_scores", [])
        out.write("\n[终端] === 阶段5 幻觉检测输出 ===\n")
        out.write(f"  support_scores: {scores}\n")
        out.write(f"  max(support_scores): {max(scores) if scores else 0}\n")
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
        if not content:
            continue
        label = "user" if role == "user" else "AI Assistant"
        lines.append(f"{label}: {content}")
    return "\n".join(lines) if lines else "(No )"


# --- Stage 1: Pre-Retrieval & Routing ---
def stage1_routing(state: RAGState) -> RAGState:
    query = state["query"]
    chat_history = state.get("chat_history") or "(No chat history.)"
    prompt_text = load_intent_routing_prompt()
    prompt = PromptTemplate.from_template(prompt_text)
    inputs = {"query": query, "chat_history": chat_history}

    def _intent_fallback() -> IntentResponse:
        raw = (prompt | chat_model | StrOutputParser()).invoke(inputs) or ""
        s = str(raw).lower()
        resp = "No Retrieval" if "no retrieval" in s else "Retrieval Needed"
        return IntentResponse(response=resp)  # type: ignore[arg-type]

    result = invoke_structured_with_retry(
        prompt=prompt,
        model=chat_model,
        schema=IntentResponse,
        inputs=inputs,
        retries=1,
        fallback=_intent_fallback,
    )
    intent = "No Retrieval" if result and "No Retrieval" in (result.response or "") else "Retrieval Needed"
    if intent == "No Retrieval":
        return {
            **state,
            "intent": intent,
            "query_list": [query],
            "documents": [],
            "refined_context": "",
            "next_stage": "generate",
        }
    # Query expansion: 1-2 rewritten queries
    exp_prompt = load_query_expansion_prompt()
    exp_template = PromptTemplate.from_template(exp_prompt)

    def _expansion_fallback() -> ExpandedQueriesResponse:
        raw = (exp_template | chat_model | StrOutputParser()).invoke({"query": query}) or ""
        try:
            obj = json.loads(raw) if isinstance(raw, str) else {}
            qs = obj.get("queries") if isinstance(obj, dict) else None
            if isinstance(qs, list) and qs:
                cleaned = [str(x).strip() for x in qs[:2] if str(x).strip()]
                if cleaned:
                    return ExpandedQueriesResponse(queries=cleaned)
        except Exception:
            pass
        return ExpandedQueriesResponse(queries=[query])

    exp_result = invoke_structured_with_retry(
        prompt=exp_template,
        model=chat_model,
        schema=ExpandedQueriesResponse,
        inputs={"query": query},
        retries=1,
        fallback=_expansion_fallback,
    )
    queries = (exp_result.queries or [query]) if exp_result else [query]
    if not isinstance(queries, list):
        queries = [queries] if queries else [query]
    query_list = [query] + [q for q in queries if q and str(q).strip() and str(q).strip() != query][:1]
    return {
        **state,
        "intent": intent,
        "query_list": query_list[:2],
        "rewritten_query_1": query_list[1] if len(query_list) > 1 else query,
        "next_stage": "retrieve",
    }


# --- Stage 2: Retrieval & CRAG Evaluator ---
def stage2_retrieve(state: RAGState) -> RAGState:
    vs = _get_vector_store()
    docs = multi_query_retrieve(vs.vector_store, state["query_list"], k_per_query=2)
    return {**state, "documents": docs, "next_stage": "evaluate_crag"}


def stage2_evaluate_crag(state: RAGState) -> RAGState:
    query = state["query"]
    docs = state["documents"]
    if not docs:
        return {
            **state,
            "refined_context": "",
            "web_results": [],
            "crag_score": 0.0,
            "crag_decision": "Incorrect",
            "need_web_search": True,
            "next_stage": "web_search",
        }
    sys.stdout.write("\n[终端] 阶段2 CRAG 评估中（Reranker 首次加载或计分可能较慢，请稍候）...\n")
    sys.stdout.flush()
    reranker = _get_reranker()
    doc_texts = [d.page_content for d in docs]
    # 原始 query + documents 与 rewrite_query_1 + documents 都评估，取最高分
    score_orig = reranker.crag_max_score(query, doc_texts)
    rew1 = state.get("rewritten_query_1") or query
    score_rew1 = reranker.crag_max_score(rew1, doc_texts)
    max_score = max(score_orig, score_rew1)
    sys.stdout.write("[终端] CRAG 计分完成，开始知识提炼...\n")
    sys.stdout.flush()
    if max_score > CRAG_CORRECT_THRESHOLD:
        decision = "Correct"
        need_web = False
        refined = refine_documents(query, docs)
        keep_docs = docs
    elif max_score >= CRAG_AMBIGUOUS_THRESHOLD:
        decision = "Ambiguous"
        need_web = True
        keep_docs = docs[:2]
        refined = refine_documents(query, keep_docs)
    else:
        decision = "Incorrect"
        need_web = True
        keep_docs = []
        refined = ""
    return {
        **state,
        "documents": keep_docs,
        "refined_context": refined,
        "crag_score": max_score,
        "crag_decision": decision,
        "need_web_search": need_web,
        "next_stage": "web_search" if need_web else "generate",
    }


# --- Stage 3: Web Search ---
def stage3_web_search(state: RAGState) -> RAGState:
    query = state["query"]
    query_list = state["query_list"]
    web_results = web_search(query_list)
    decision = state.get("crag_decision", "Incorrect")
    refined = state.get("refined_context", "")
    # Only actual evidence can be passed to generation and support checking.
    if not web_results:
        if decision != "Ambiguous" or not state.get("documents"):
            return {
                **state, "web_results": [], "documents": [], "refined_context": "",
                "answer": "", "final_answer": INSUFFICIENT_EVIDENCE,
                "need_web_search": False, "next_stage": "end",
            }
        return {
            **state,
            "web_results": [],
            "need_web_search": False,
            "next_stage": "generate",
        }

    # web_results 有 1/2 条时：若两条高度相似则去重一条（用 reranker 近似相似度）
    web_kept = web_results
    if len(web_results) >= 2:
        try:
            reranker = _get_reranker()
            a = web_results[0].page_content
            b = web_results[1].page_content
            # 用双向 (a,b) 与 (b,a) 的平均分近似相似度
            sim_scores = reranker.compute_scores([(a, b), (b, a)], normalize=True)
            sim = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0
            sys.stdout.write(f"[终端] Web 结果相似度(近似): {sim}\n")
            sys.stdout.flush()
            if sim >= 0.7:
                web_kept = [web_results[0]]
        except Exception as e:
            logger.warning(f"[stage3_web_search] web dedupe failed: {e}")

    # 对 web results 做 knowledge refinement，控制上下文长度（LLM 调用，可能较慢）
    sys.stdout.write("\n[终端] 阶段3 正在对网络结果做知识提炼（LLM 可能较慢，请稍候）...\n")
    sys.stdout.flush()
    refined_web = refine_documents(query, web_kept)
    sys.stdout.write("[终端] 阶段3 知识提炼完成\n")
    sys.stdout.flush()

    # Path A: Incorrect -> context 只用提炼后的网络结果（documents 只保留 web 原始数据）
    # Path B: Ambiguous -> context = 向量库提炼 + 网络结果提炼
    if decision == "Incorrect":
        new_docs = web_kept
        new_context = refined_web
    else:
        new_docs = state.get("documents", []) + web_kept
        new_context = (refined + "\n\n" + refined_web).strip() if refined_web else refined
    return {
        **state,
        "web_results": web_kept,
        "documents": new_docs,
        "refined_context": new_context,
        "need_web_search": False,
        "next_stage": "generate",
    }


# --- Stage 4: Generation ---
def stage4_generate(state: RAGState) -> RAGState:
    query = state["query"]
    chat_history = state.get("chat_history") or "(No chat history.)"
    context = state.get("refined_context") or ""
    if not context and state.get("documents"):
        context = "\n\n".join(d.page_content for d in state["documents"])
    prompt_text = load_generation_prompt()
    prompt = PromptTemplate.from_template(prompt_text)
    chain = prompt | chat_model | StrOutputParser()
    answer = chain.invoke({
        "query": query,
        "chat_history": chat_history,
        "context": context or "(No reference documents.)",
    })
    return {
        **state,
        "answer": answer or "",
        "next_stage": "support_check",
    }


# --- Stage 5: Reflection — Support Check (hallucination) ---
def stage5_support_check(state: RAGState) -> RAGState:
    """Gate retrieval answers on original evidence, even after the last retry."""
    if state["intent"] == "No Retrieval":
        return {**state, "support_scores": [], "next_stage": "utility_check"}
    docs = [d.page_content for d in state.get("documents", []) if d.page_content.strip()]
    answer = state["answer"].strip()
    scores = _get_reranker().support_scores(answer, docs) if docs and answer else []
    if scores and max(scores) >= SUPPORT_THRESHOLD:
        return {**state, "support_scores": scores, "next_stage": "utility_check"}
    halluci = state.get("halluci_generate_counter", 0)
    if docs and halluci < MAX_HALLUCI_GENERATE:
        return {
            **state,
            "support_scores": scores,
            "next_stage": "generate",
            "halluci_generate_counter": halluci + 1,
        }
    return {
        **state, "support_scores": scores, "answer": "",
        "final_answer": INSUFFICIENT_EVIDENCE, "next_stage": "end",
    }


# --- Stage 5: Utility Check ---
def stage5_utility_check(state: RAGState) -> RAGState:
    query = state["query"]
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
        return {**state, "utility": utility, "final_answer": answer, "next_stage": "end"}
    if state["intent"] == "No Retrieval" or overall >= MAX_OVERALL_GENERATE:
        return {**state, "utility": utility, "answer": "", "final_answer": UNRESOLVED, "next_stage": "end"}
    # Not Useful: rewrite query -> Rewritten_Query_2, compare with Rewritten_Query_1
    exp_prompt = load_query_expansion_prompt()
    exp_template = PromptTemplate.from_template(exp_prompt)
    expansion = invoke_structured_with_retry(
        prompt=exp_template, model=chat_model, schema=ExpandedQueriesResponse,
        inputs={"query": query}, retries=1,
        fallback=lambda: ExpandedQueriesResponse(queries=[query]),
    )
    rew2 = expansion.queries[0].strip() or query
    query_list = list(dict.fromkeys([query, rew2]))
    rew1 = state.get("rewritten_query_1", query)
    sim = query_similarity(rew1, rew2)
    if sim >= QUERY_SIM_THRESHOLD:
        # Path B: web search only, then generate
        web_results = web_search(query_list)
        # 对 web results 做去重与精炼，避免上下文膨胀
        web_kept = web_results
        if len(web_results) >= 2:
            try:
                reranker = _get_reranker()
                a = web_results[0].page_content
                b = web_results[1].page_content
                sim_scores = reranker.compute_scores([(a, b), (b, a)], normalize=True)
                web_sim = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0
                if web_sim >= 0.7:
                    web_kept = [web_results[0]]
            except Exception as e:
                logger.warning(f"[stage5_utility_check] web dedupe failed: {e}")
        refined_web = refine_documents(query, web_kept) if web_kept else ""
        refined = (state.get("refined_context", "") + "\n\n" + refined_web).strip() if refined_web else state.get("refined_context", "")
        return {
            **state,
            "utility": utility,
            "rewritten_query_2": rew2,
            "query_sim": sim,
            "overall_generate_counter": overall + 1,
            "documents": state.get("documents", []) + web_kept,
            "refined_context": refined,
            "next_stage": "generate",
        }
    # Full loop: reset and go back to retrieve (with context management)
    return {
        **state,
        "utility": utility,
        "rewritten_query_2": rew2,
        "query_sim": sim,
        "overall_generate_counter": overall + 1,
        "query_list": query_list,
        "rewritten_query_1": rew2,
        "next_stage": "retrieve",
    }


# --- Build graph ---
def build_rag_graph():
    workflow = StateGraph(RAGState)

    workflow.add_node("stage1_routing", stage1_routing)
    workflow.add_node("stage2_retrieve", stage2_retrieve)
    workflow.add_node("stage2_evaluate_crag", stage2_evaluate_crag)
    workflow.add_node("stage3_web_search", stage3_web_search)
    workflow.add_node("stage4_generate", stage4_generate)
    workflow.add_node("stage5_support_check", stage5_support_check)
    workflow.add_node("stage5_utility_check", stage5_utility_check)

    workflow.set_entry_point("stage1_routing")

    def after_routing(state: RAGState):
        n = state.get("next_stage", "retrieve")
        # ["stage2_retrieve", "stage4_generate"] -> 0 or 1
        if n == "generate":
            return "stage4_generate"
        return "stage2_retrieve"
        #return 1 if n == "generate" else 0

    def after_evaluate(state: RAGState):
        n = state.get("next_stage", "generate")
        # ["stage3_web_search", "stage4_generate"] -> 0 or 1
        if n == "web_search":
            return "stage3_web_search"
        return "stage4_generate"
        #return 0 if n == "web_search" else 1

    def after_support(state: RAGState):
        n = state.get("next_stage", "utility_check")
        if n == "end":
            return END
        # ["stage4_generate", "stage5_utility_check"] -> 0 or 1
        if n == "generate":
            return "stage4_generate"
        return "stage5_utility_check"
        #return 0 if n == "generate" else 1

    def after_utility(state: RAGState):
        n = state.get("next_stage", "end")
        if n == "end":
            return END
        if n == "generate":
            return "stage4_generate"
        return "stage2_retrieve"

    workflow.add_conditional_edges("stage1_routing", after_routing, ["stage2_retrieve", "stage4_generate"])
    workflow.add_edge("stage2_retrieve", "stage2_evaluate_crag")
    workflow.add_conditional_edges("stage2_evaluate_crag", after_evaluate, ["stage3_web_search", "stage4_generate"])
    workflow.add_conditional_edges(
        "stage3_web_search", lambda s: s["next_stage"],
        {"generate": "stage4_generate", "end": END},
    )
    workflow.add_edge("stage4_generate", "stage5_support_check")
    workflow.add_conditional_edges("stage5_support_check", after_support, [END, "stage4_generate", "stage5_utility_check"])
    workflow.add_conditional_edges("stage5_utility_check", after_utility, [END, "stage4_generate", "stage2_retrieve"])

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
    return (final_state or {}).get("final_answer") or UNRESOLVED


def run_rag_stream(
    query: str,
    thread_id: str | None = None,
    chat_history: list | None = None,
):
    """
    Run RAG graph with real-time workflow progress.
    chat_history: 多轮对话历史，格式 [{role, content}, ...]，用于意图路由与生成。
    """
    graph = build_rag_graph()
    config = {"configurable": {"thread_id": thread_id or "default"}}
    history_str = _format_chat_history(chat_history or [])
    initial: RAGState = _initial_state(query, chat_history=history_str)
    sys.stdout.write(f"\n[终端] 当前 query: {query}\n")
    sys.stdout.flush()
    try:
        # stream_mode="updates" yields {node_name: state_update} per node（或部分版本为 tuple）
        for chunk in graph.stream(initial, config=config, stream_mode="updates"):
            node_name = None
            update = None
            if isinstance(chunk, dict):
                for k in chunk:
                    node_name = k
                    update = chunk[k]
                    break
            elif isinstance(chunk, (list, tuple)) and len(chunk) >= 2:
                node_name = chunk[0]
                update = chunk[1] if len(chunk) > 1 else {}
            if node_name:
                if update:
                    _print_stage_debug(node_name, update)
                label = STAGE_LABELS.get(node_name, node_name)
                yield f"▶ {label}\n"
        # 流结束后从 checkpoint 取最终状态（兼容 .values 或直接为 dict）
        state = graph.get_state(config)
        values = getattr(state, "values", state) if state else {}
        answer = (values or {}).get("final_answer") or UNRESOLVED
    except Exception as e:
        logger.exception("run_rag_stream error")
        answer = f"[执行出错: {e}]"
    yield "\n--- 回答 ---\n\n"
    for char in (answer or ""):
        yield char


def _initial_state(query: str, chat_history: str = "") -> RAGState:
    return {
        "query": query,
        "chat_history": chat_history or "(无)",
        "query_list": [],
        "intent": "",
        "documents": [],
        "refined_context": "",
        "crag_score": 0.0,
        "crag_decision": "Incorrect",
        "need_web_search": False,
        "web_results": [],
        "answer": "",
        "support_scores": [],
        "halluci_generate_counter": 0,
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
