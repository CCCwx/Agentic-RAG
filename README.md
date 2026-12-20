# Robust Agentic RAG v2.0 🤖

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-1.2.9-green)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0.8-orange)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Memory-blue)](https://www.postgresql.org/)

A robust **Agentic RAG** system built with **LangGraph**. Unlike traditional linear RAG chains, this system utilizes a graph-based orchestration with **PostgreSQL-backed long-term memory** to provide adaptive capabilities such as **Intent Routing**, **Corrective RAG (CRAG)**, **Web Search Fallback**, **Hallucination Detection**, and **Utility Checks**. It aims to solve common RAG issues like retrieval inaccuracy, hallucinations, and context insufficiency.

## Local setup

Use Python 3.11 and a current [Codex CLI](https://developers.openai.com/codex/noninteractive/).
Sign in with ChatGPT using `codex login` if `codex login status` reports no login.
Run these commands from the repository root in your Python environment.

```powershell
python -m pip install -r requirements.txt
python -m rag.vector_store
python -m streamlit run app.py
```

The default chat provider runs a separate `codex exec` process per model call.
Routing, rewriting, knowledge extraction, generation and utility checks send their
prompts (including applicable history and retrieved text) to OpenAI and use Codex
quota. This mode is intended for a local, single-user app. It uses a temporary
working directory, read-only sandbox, disabled shell, plugins, apps and web search,
and ignores user config. Only the final response is consumed.

- Set `CODEX_BIN` to the CLI executable if it is outside PATH. Set `RAG_CODEX_MODEL` to override the CLI default.
- To use Gemini for chat, set `RAG_CHAT_PROVIDER=gemini` and `GOOGLE_API_KEY` in `.env`. There is no automatic provider switch.
- Optional Bright Data web search uses `BRIGHT_DATA_API_KEY` and Node.js. Optional PostgreSQL conversation storage uses `DATABASE_URL`. See `.env.example`.
- BGE embedding and reranking run locally. The first run downloads about 1.2 GB of pinned model weights. Keep local documents in `data/`. Restart the app after changing documents or index settings.
- The first retrieval and `python -m rag.vector_store` synchronize the actual Chroma chunk IDs in `.rag/index/`. Model and splitter changes select a new collection. The legacy `chroma_db/` and `md5.text` are ignored.
- Run the offline regression suite with `python -m pip install pytest` and `python -B -m pytest -q tests`.

## ✨ Key Features
* **🧠 Intent routing and follow-ups:** Retrieval requests with history get one extra model step to resolve references. The standalone question drives expansion, retrieval, refinement and utility checks. Generation still receives the original message and history. When web search is enabled, search queries can include the resolved subject from earlier turns.
* **💾 Conversation history:** Optional **PostgreSQL** storage returns the latest 50 messages for the current thread in chronological order.
* **⚖️ CRAG (Corrective RAG):** Scores each candidate against the standalone question and an optional expansion in one batch. The graph stores all candidate scores and selection flags in `document_scores`.
    * **Correct:** Refines selected evidence when both the mean retained score and at least one standalone score reach the strong threshold.
    * **Ambiguous:** Keeps filtered evidence and requests web search when either condition fails.
    * **Incorrect:** Discards retrieved documents and relies solely on Web Search.
* **🌐 Web Search Enhancement (MCP):** Integrates **Model Context Protocol (MCP)** and **Bright Data** to fetch fresh information when the local knowledge base is insufficient.
* **🛡️ Self-Reflection & Hallucination Check:**
    * **Support Check:** Verifies if the generated answer is supported by the documents to minimize hallucinations.
    * **Utility Check:** Evaluates if the answer actually addresses the user's query. If not, it rewrites the query and retries.
* **📝 Knowledge Refinement:** Extracts core bullet points from verbose documents to reduce context noise.
* **💬 Streaming UI:** A Streamlit-based chat interface that visualizes the Agent's thought process (Graph execution path) in real-time.

## Retrieval evaluation

Run `python -B -m evaluation.retrieval --output .rag/retrieval.json` with cached BGE weights.
The [benchmark and results](evaluation/README.md) compare the old workflow, reranking
on identical candidates, and the new pipeline. The benchmark uses an isolated in-memory
Chroma collection, recorded follow-up rewrites and fixed expansions. It makes no chat
or web search calls. Configure per-query depth in `config/chroma.yml` and ranking
thresholds, expansion weight and retained document limit in `config/rag.yml`.

## 🏗️ System Architecture (Workflow)

The system implements a state machine using LangGraph:

```mermaid
graph TD
    %% --- 样式定义 ---
    classDef db fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef ext fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    classDef process fill:#f3e5f5,stroke:#4a148c,stroke-width:2px;
    classDef decision fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,stroke-dasharray: 5 5;
    classDef term fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;

    %% --- 外部实体与数据库 ---
    User(["👤 User / Client"])
    Postgres["🗄️ PostgreSQL\nLong-term Memory"]:::db
    Chroma["🗄️ ChromaDB\nVector Store"]:::db
    %% 修复：移除了多余的右括号，并添加了双引号
    WebSearch[["🌐 Web Search\n(Bright Data / MCP)"]]:::ext

    %% --- 流程开始 ---
    User --> |"Query"| Start([Start])
    Postgres -.-> |"Load Chat History"| Start

    %% --- Stage 1: 意图与路由 ---
    subgraph Stage1 [Stage 1: Pre-Retrieval]
        Start --> Intent{"Intent Routing"}:::decision
        Intent -- "Chat / Self-Ref" --> NoRetrieval["Pass Through"]:::process
        Intent -- "External Knowledge" --> Resolve["Resolve references if history exists"]:::process
        Resolve --> Rewriter["Standalone query + optional expansion"]:::process
    end

    %% --- Stage 2: 检索与评估 ---
    subgraph Stage2 [Stage 2: Retrieval & Evaluation]
        Rewriter --> MultiRetrieve["Multi-Query Retrieval"]:::process
        MultiRetrieve <--> |"Fetch Top-k Docs"| Chroma
        
        MultiRetrieve --> Rank["Deduplicate, rerank and filter"]:::process
        Rank --> CRAG{"CRAG evidence assessment"}:::decision
        CRAG -- "Correct" --> FilterDocs["Refine selected evidence"]:::process
        CRAG -- "Ambiguous" --> WebTrigger["Keep Partial + Trigger Search"]:::process
        CRAG -- "Incorrect" --> DropDocs["Drop Docs + Trigger Search"]:::process
    end

    %% --- Stage 3: 网络搜索 ---
    subgraph Stage3 [Stage 3: Web Search Augmentation]
        WebTrigger --> CallMCP["Call MCP Client"]:::process
        DropDocs --> CallMCP
        CallMCP <--> |"Search Query"| WebSearch
    CallMCP --> Refine["Knowledge Refinement\n(LLM Summarization)"]:::process
    CallMCP -->|"No evidence"| Insufficient["Insufficient evidence"]:::term
    end

    %% --- Stage 4: 生成 ---
    subgraph Stage4 [Stage 4: Generation]
        NoRetrieval --> Generator["LLM Generator"]:::process
        FilterDocs --> Generator
        Refine --> Generator
        
        Postgres -.-> |"Inject History Context"| Generator
    end

    %% --- Stage 5: 反思与闭环 ---
    subgraph Stage5 [Stage 5: Reflection Loop]
        Generator --> SupportCheck{"Hallucination Check\n(Reranker)"}:::decision
        
        SupportCheck -- "Unsupported (<0.3)" --> RetryGen["Retry Generation\n(Max 2 times)"]:::process
        RetryGen --> Generator
        SupportCheck -->|"Retries exhausted"| Insufficient
        
        SupportCheck -- "Supported" --> UtilityCheck{"Utility Check\n(LLM Judge)"}:::decision
        
        UtilityCheck -- "Not Useful" --> RewriteLoop["Rewrite Query (v2)"]:::process
        RewriteLoop --> CheckSim{"Similarity Check"}:::decision
        
        CheckSim -- "High Sim (Loop)" --> ForceWeb["Force Web Search"]:::process
        CheckSim -- "New Angle" --> Backtrack["Backtrack to Stage 2"]:::process
        
        Backtrack --> MultiRetrieve
        ForceWeb --> CallMCP
    end

    %% --- 结束 ---
    UtilityCheck -- "Useful" --> End([End / Final Answer]):::term
    
    %% --- 存储记忆 ---
    End -.-> |"Save Turn"| Postgres
```
