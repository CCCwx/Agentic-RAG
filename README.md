# Robust Agentic RAG v2.0

Ask questions about English and Chinese PDFs and text files, then inspect the passages and page images behind each answer. The app uses **LangGraph** to coordinate retrieval, drafting, and claim verification. **Streamlit** shows progress, the final answer, and numbered citations.

For example, ask “What color are the histogram bars in Figure 17?” The figure number helps locate the page. A vision model reads the chart, then receives the same page again to check the proposed answer. Expand the source panel to compare the interpretation with the original image.

[Quick start](#quick-start) · [Architecture](#architecture) · [Model configuration](#model-configuration) · [PDF processing](#pdf-processing-and-visual-retrieval) · [Benchmarks](#benchmarks) · [Python API](#python-api)

## Quick start

Use Python 3.11 and run the commands from the repository root. Create a virtual environment and copy [.env.example](.env.example) only if you have no existing `.env` file.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

1. **Choose a chat provider.** The default uses an installed Codex CLI authenticated with `codex login`. For a local server, third-party API, or Gemini, follow [Model configuration](#model-configuration). API users can skip CLI installation.
2. **Add documents.** Place PDFs and UTF-8 text files in `data/` or its subdirectories. The repository includes a [fictional NovaCore manual](data/test.txt) in Chinese for a first test.
3. **Build the index and launch the app.** The local BGE encoder and reranker require about 1.2 GB of model files on first use.

```bash
python -m rag.vector_store
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Try “What is the design target for NovaCore’s energy conversion efficiency?” Follow up with “Which two energy sources does it use?”

The first retrieval also synchronizes the index. After adding, changing, or removing documents, run the indexing command again and restart the app.

## Architecture

[app.py](app.py) manages the interface and conversation history. [agent/corrective_graph.py](agent/corrective_graph.py) defines the active LangGraph workflow. Document parsing and index synchronization precede retrieval. Drafting, verification, and the final usefulness check use separate model calls.

```mermaid
flowchart TD
    Q["Question and history"] --> R{"Retrieve evidence?"}
    R -->|No| Chat["Answer from the conversation"]
    Chat --> Review{"Useful reply?"}
    Review -->|Yes| Plain["Return reply"]
    Review -->|No| Stop["Abstain"]
    R -->|Yes| Prep["Resolve follow-ups and expand the query"]
    Prep --> Local["Search text, figure and table IDs, and optional page embeddings"]
    Local --> Rank["Rerank, fuse results, and assess evidence with CRAG"]
    Rank -->|Strong evidence or explicit ID match| Evidence["Collect evidence and source IDs"]
    Rank -->|Weak or missing evidence| Web["Try web search and retain useful local evidence"]
    Web -->|Evidence available| Evidence
    Web -->|No evidence| Stop
    Evidence --> Read["Select excerpts or read tables, OCR text, and images"]
    Read --> Draft["Draft individual claims"]
    Draft --> Verify{"Does the evidence support every claim?"}
    Verify -->|Yes| Useful{"Does the answer address the question?"}
    Verify -->|Contradiction| Revise["Revise using evidence and feedback"]
    Verify -->|Insufficient evidence| More["Supplement local evidence once if available"]
    More --> Revise
    Revise --> Draft
    Verify -->|Invalid report or retries exhausted| Stop
    Useful -->|Yes| Done["Publish with numbered citations"]
    Useful -->|New query| Local
    Useful -->|Similar query| Web
    Useful -->|Retries exhausted| Stop
```

### Retrieval and corrective RAG

| Stage | How it works |
| --- | --- |
| [Index synchronization](rag/vector_store.py) | Each chunk gets an ID based on its source, location, and content. The service reconciles IDs against Chroma and verifies new writes before deleting stale entries. |
| Text encoding | [BGE small zh v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) produces normalized 512-dimensional vectors locally. Prose defaults to 500-character chunks with 200 characters of overlap. Table groups keep rows intact, even when a row exceeds that limit. |
| [Query preparation](rag/query.py) | Resolve references in follow-ups, retain the original question for generation, and add at most one distinct expansion. Each query retrieves four candidates by default. Explicit references such as “Table 5a” trigger an additional lookup. Extra prose candidates can enter when layout records occupy the initial results. |
| [Reranking and fusion](utils/retrieval_utils.py) | [BGE reranker base](https://huggingface.co/BAAI/bge-reranker-base) scores candidates in a batch. When visual retrieval is active, the standalone question also searches page images. Reciprocal rank fusion combines both rankings and gives each distinct image one visual vote. |
| [Evidence selection](rag/crag.py) | Filter explicit model or version conflicts, prioritize matching figure and table IDs, and keep at most three results by default. A strong visual rank can surface a page with little searchable text. |

For text retrieval, the reranking score is `primary + 0.25 × max(0, expansion − primary)`. A weak expansion cannot lower a strong primary score. The default relevance cutoff is 0.30. Explicit references and visual candidates have separate retention rules. The verifier never uses retrieval scores as proof.

| CRAG decision | Condition | Next step |
| --- | --- | --- |
| `Correct` | The mean retained score and at least one primary score both reach 0.70 | Use local evidence |
| `Ambiguous` | Some evidence remains, but the strong-match criteria are unmet | Keep the local evidence and try web search |
| `Incorrect` | No candidates survive filtering | Try web search and abstain if it yields no evidence |

An explicit figure or table match skips the initial web fallback. Configure chunking and retrieval depth in [config/chroma.yml](config/chroma.yml). Model revisions, thresholds, expansion weight, and the selection limit live in [config/rag.yml](config/rag.yml).

### Evidence tracking and claim-level verification

1. **Record the source.** The [evidence ledger](rag/evidence.py) retains stable IDs, locations, and original content. For prose, the app selects verbatim excerpts and falls back to the original text if extraction fails. It labels normalized tables, OCR readings, and model interpretations separately. Search-only image descriptions cannot serve as quotations.
2. **Check each claim.** The [verification pipeline](rag/verification.py) accepts up to 20 individual claims per draft and checks them in one batch. Each claim needs exactly one verdict. The app validates evidence IDs, exact quotes, numeric coverage, and figure or table references. A figure number cannot stand in for a measurement.
3. **Revise or abstain.** `SUPPORTED` requires a supporting quotation. `CONTRADICTED` requires a counterquote and triggers revision. `NOT_ENOUGH_INFO` can trigger one supplementary local search. Each question allows two verification retries. The app withholds empty drafts, drafts with invalid verification reports, and drafts that exhaust the retry budget.
4. **Assess usefulness.** Once every claim passes, a separate check determines whether the answer addresses the question. It can request up to two new searches. If the new and previous query expansions have similarity of 0.9 or higher, the graph tries web search. Otherwise it revisits the local index. The app assigns citation numbers only after approval.

Conversation-only replies skip evidence verification and still receive a usefulness check. Exact quotes establish traceability. The model can still misread units, negation, or chart values, so inspect the original page for critical measurements.

## Model configuration

[model/factory.py](model/factory.py) selects chat and vision providers independently. Environment variables take precedence over `.env`, followed by project defaults. Restart the process after changing settings. There is no automatic provider failover.

| Use case | `RAG_CHAT_PROVIDER` | `RAG_PDF_VISION` | `RAG_VISION_PROVIDER` |
| --- | --- | --- | --- |
| Codex CLI with image input, the default | `codex` | `on_demand` | `chat` |
| Local or third-party multimodal API | `api` | `on_demand` | `chat` |
| Text-only API with local OCR | `api` | `ocr` | Unused |
| Separate chat and vision APIs | `api` | `on_demand` | `api` |
| CLI for chat and an API for images | `codex` | `on_demand` | `api` |
| Gemini for chat and images | `gemini` | `on_demand` | `chat` |

### Codex CLI and Gemini

- **Codex CLI** runs `codex exec` with the current user's login. Each call uses a temporary directory and a read-only sandbox with the shell, plugins, apps, and built-in web search disabled. Set `CODEX_BIN` to specify the executable or `RAG_CODEX_MODEL` to override the CLI default. This setup targets local, single-user deployments and consumes account quota.
- **Gemini** requires `RAG_CHAT_PROVIDER=gemini` and `GOOGLE_API_KEY`. Set `RAG_GEMINI_MODEL` to override the model name in [config/rag.yml](config/rag.yml). For on-demand reading, choose a model that accepts images.

### Chat Completions APIs

This example connects to a local multimodal server. For a third-party service, replace the base URL and model name and set `RAG_API_KEY` if required.

```dotenv
RAG_CHAT_PROVIDER=api
RAG_API_BASE_URL=http://127.0.0.1:8000/v1
RAG_API_MODEL=your-served-model
RAG_API_FORMAT=json_object
RAG_API_TIMEOUT=120
RAG_PDF_VISION=on_demand
RAG_VISION_PROVIDER=chat
RAG_VISUAL_RETRIEVER=siglip2
```

The [HTTP adapter](model/compatible.py) appends `/chat/completions` to the base URL, supports bearer authentication, and expects a non-streaming response in `choices[0].message.content`. Vision endpoints must accept PNG data URLs through `image_url`. For a text-only server, choose `ocr` or `disabled` for PDF processing.

| `RAG_API_FORMAT` | Server capability |
| --- | --- |
| `json_object` | JSON mode, the default |
| `json_schema` | Strict JSON Schema support |
| `prompt` | Prompt-based formatting for servers without `response_format` |

All three modes validate structured responses locally with Pydantic. To use a separate vision model, set `RAG_VISION_PROVIDER=api` and `RAG_VISION_API_MODEL`. The same base URL inherits the chat API settings by default. For a different `RAG_VISION_API_BASE_URL`, configure `RAG_VISION_API_KEY`, `RAG_VISION_API_FORMAT`, and `RAG_VISION_API_TIMEOUT` as needed. The adapter never forwards chat credentials to a different API base URL.

## PDF processing and visual retrieval

`RAG_PDF_VISION` controls **how the app reads a page**. `RAG_VISUAL_RETRIEVER` controls **how it finds a page**. With the defaults, the app searches text, captions, and tables, then reads relevant images on demand. Both variables override [config/chroma.yml](config/chroma.yml).

### Page processing

The [PDF parser](rag/pdf_ingestion.py) uses PyPDFLoader for body text, pdfplumber for captions and ruled tables, and PDFium for page images. Table chunks repeat column headers and can carry a table identifier across consecutive pages with matching headers. Full-page PNGs preserve legends and nearby labels.

| `RAG_PDF_VISION` | At indexing time | During a question |
| --- | --- | --- |
| `on_demand` (default) | Extract text, tables, and captions locally. Cache relevant page images. | Read up to two selected pages for the question. Attach the originals again when verifying visual claims. |
| `index` | Also ask a vision model to describe visual pages for retrieval. This can incur a model call per detected page. | Read and verify the selected images for each question. Useful when captions are sparse. |
| `ocr` | Run [RapidOCR](rag/ocr.py) on the CPU. Store text, bounding boxes, confidence scores, and previews. | Verify recognized strings as text. No page images go to the chat or vision service. |
| `disabled` | Extract text, tables, and captions without rendering images. | Use text only and disable visual vector search. |

For OCR, run `python -m pip install -r requirements-ocr.txt`. OCR helps with scanned text but cannot reliably recover colors, bar heights, or photographic details. Borderless tables and merged cells can lose alignment. If on-demand image reading fails, the graph can still use the available text. A missing image required for verification blocks publication of the draft.

### Optional visual index

| `RAG_VISUAL_RETRIEVER` | Additional model files | Retrieval method |
| --- | ---: | --- |
| `disabled` (default) | None | BGE and explicit figure or table references. On-demand reading remains available. |
| `siglip2` | ~382 MB | [SigLIP 2 ONNX](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/tree/main/onnx) uses a UINT8 image encoder and an INT8 text encoder on the CPU. It compares normalized 768-dimensional vectors using cosine similarity. |
| `colpali` | ~5.9 GB | [ColPali](https://huggingface.co/vidore/colpali-v1.3-hf) sums each query token's best match across page vectors. Install compatible versions of PyTorch and torchvision. Set `RAG_VISUAL_DEVICE` to `auto`, `cpu`, or `cuda`. |

Start with `siglip2` on a laptop. It encodes each page at 224×224, so tiny labels can disappear. Use the full page to verify readings. ColPali and BGE together can exhaust an 8 GB GPU. The lightweight benchmark below covers SigLIP 2 only.

The [visual index](rag/visual_index.py) deduplicates rendered pages by content and caches FP16 arrays for pages with image, caption, table, or OCR records. Synchronization limits search to current documents. Exact scoring scans every indexed image, so latency grows with the corpus. In OCR mode, visual ranking can surface table and OCR text for verification.

### Optional services and data handling

| Component | Configuration and data flow |
| --- | --- |
| Web search | Set `BRIGHT_DATA_API_KEY` and install Node.js. The [MCP client](mcp_server.py) launches Bright Data through `npx`. The app checks up to three search snippets per query and links to the source when available. It does not fetch full web pages for verification. |
| PostgreSQL | Set `DATABASE_URL`. The app tries to create `conversation_memory`, loads the latest 50 messages for the current `thread_id`, and saves the question and final reply text. If the database is unavailable, it uses Streamlit session history. Each new session gets a new ID. |
| Model providers | Chat calls can include questions, history, retrieved text, and OCR readings. Search queries can include subjects resolved from earlier turns. Vision calls can include complete pages, surrounding content, and claims to verify. |
| Local storage | Pinned weights live in `checkpoints/`. The app copies existing matching Hugging Face snapshots and downloads missing files into the project. Chroma, layout, and visual indexes live in `.rag/index/`. Page images and readings live in `.rag/pdf-assets/`. The current index ignores legacy `chroma_db/` and `md5.text`. Cached files may outlive their source documents. |

For local processing, prepare the weights in advance, use local model endpoints, and leave external search and remote storage unconfigured. Local OCR can still supply text to a remote chat provider. Protect your `.env`, documents, caches, terminal output, and logs.

## Benchmarks

Two project-specific regression datasets cover text retrieval and bilingual PDF questions. **Finding the right page, matching a quote, and answering correctly are separate measurements.** The team used these cases during development and tuning. Neither dataset has an independent test split.

### Text retrieval and CRAG

The text benchmark pairs [16 synthetic passages](evaluation/corpus.json) with [24 Chinese questions](evaluation/queries.jsonl). Of the 20 answerable questions, six are follow-ups and three require two sources. Four questions have no matching evidence. The test uses an in-memory Chroma collection and fixed query expansions and follow-up rewrites. It makes no chat or web search calls.

| Strategy | Candidate recall | Recall@2 | MRR | Follow-up hits at rank 1 | Context precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical baseline [300b5b8](https://github.com/CCCwx/Agentic-RAG/commit/300b5b8) | 95.0% | 75.0% | 0.80 | 3/6 | 20/49 |
| Same candidates with new reranking and filtering | 95.0% | 90.0% | 0.95 | 5/6 | 20/34 |
| Current pipeline with follow-up resolution and deeper retrieval | 100.0% | **97.5%** | **1.00** | **6/6** | 23/41 |

Recall@2 averages the share of labeled evidence found in the first two selected results for each answerable question. Mean reciprocal rank (MRR) considers only the first relevant result. The current pipeline cleared local evidence for all four unanswerable questions. It also retained 18 passages without relevance labels. See the [per-question results](evaluation/results/retrieval.json).

### PDF page retrieval

| Dataset | Source | Pages | Questions |
| --- | --- | ---: | ---: |
| [Chinese](evaluation/pdf_zh.json) | China Meteorological Administration, [China Climate Bulletin 2023](https://www.cma.gov.cn/zfxxgk/gknr/qxbg/202402/W020240223586744867426.pdf) | 66 | 12 |
| [English](evaluation/pdf_en.json) | National Hurricane Center, [Hurricane Ian](https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf) | 72 | 12 |

Each set contains four table questions, two figure questions answerable from text, four questions requiring visual inspection, one body-text control, and one missing-field question. The two documents have separate indexes with 120 distinct rendered images in total. The test uses the original questions without query expansion or web search.

| Strategy | Chinese hits@3 | English hits@3 | Overall hits@1 | Overall hits@3 |
| --- | ---: | ---: | ---: | ---: |
| BGE text and figure/table IDs | 11/12 | 12/12 | 22/24 | 23/24 |
| SigLIP 2 alone | 2/12 | 5/12 | 3/24 | 7/24 |
| BGE and SigLIP 2 combined | 11/12 | 12/12 | **23/24** | **23/24** |

A hit means a result landed on at least one labeled page. The text and hybrid settings select up to three chunks. Visual retrieval alone selects three pages. Hybrid retrieval moved the target page for English T2 from second to first place. The top-three hit count stayed the same. Many questions name a figure or table explicitly, which limits how much this comparison tells us about unlabeled images. See the page rankings for [Chinese](evaluation/results/retrieval-siglip2-zh.json) and [English](evaluation/results/retrieval-siglip2-en.json).

### Historical text-only answering baseline

Before the app could read page images, it retrieved a target page on the first pass for **17 of 20** chart and table questions. It answered **9 of 20** completely correctly and cited a target page for **8 of those 9**. It answered 6/8 table questions, 3/4 text-supported figure questions, and 0/8 visual-only questions correctly. It also passed both body-text controls and abstained on both missing-field questions. All 17 published quotes matched their source chunks.

These are manually graded historical results. **The current multimodal pipeline has no complete 24-question end-to-end accuracy score yet.** After downloading the PDFs, open the [historical report](output/pdf/benchmark.html) locally to compare questions, reference answers, model outputs, and original pages.

### Reproduce the results

Run these commands from the repository root. The retrieval benchmarks run locally once you have the model weights and source documents. The PDF downloader checks the SHA-256 digests recorded in the question sets and leaves the app's `data/` directory untouched.

```bash
python -m evaluation.retrieval --output .rag/retrieval.json
python -m evaluation.download_pdfs
python -m evaluation.visual_retrieval zh
python -m evaluation.visual_retrieval en
```

For end-to-end evaluation, [configure a provider](#model-configuration) first. This example runs two English cases and audits their citations offline. The answering step uses model quota. The audit checks sources, chunks, and quoted text. Correctness still requires human review.

```bash
python -m evaluation.pdf_benchmark en --cases T1 V1 --output .rag/pdf-eval/demo-en
python -m evaluation.pdf_benchmark en --cases T1 V1 --output .rag/pdf-eval/demo-en --audit
```

Omit `--cases` to run the full set for a language. Use `zh` for the Chinese set. Choose separate output directories for each configuration. The [evaluation guide](evaluation/README.md) covers scoring, failure analysis, OCR comparisons, chunk replay, and citation audits.

## Python API

```python
from agent.corrective_graph import run_rag_events

for event in run_rag_events("What is NovaCore's energy conversion efficiency?", thread_id="demo"):
    if event["type"] == "progress":
        print(event["label"])
    else:
        print(event["answer"])
        for source in event["sources"]:
            print(source["number"], source["location"], source["quote"])
```

- `run_rag_events` emits progress updates and one final event with the cited `answer`, structured `sources`, and plain `history_text`. Raw `page` and `chunk_index` start at zero. The UI displays positions starting at one.
- `run_rag` returns a single string with references. `run_rag_stream` emits progress and the final answer as text. For multi-turn conversations, pass `chat_history` as a list of messages with `role` and `content`.
- The graph keeps `document_scores`, `evidence`, and `verification_history` for diagnostics. Streamlit shows only progress and final results. Rejected drafts stay out of conversation history.

### Repository map

| Path | Responsibility |
| --- | --- |
| [app.py](app.py) and [agent/](agent/) | Streamlit UI, LangGraph workflow, and optional web search |
| [model/](model/) | CLI and HTTP adapters, Gemini selection, local encoders, and model weights |
| [rag/](rag/) | Document ingestion, index synchronization, CRAG, evidence tracking, page reading, and verification |
| [utils/](utils/) | Candidate merging, reranking, excerpt selection, structured retries, and PostgreSQL history |
| [config/](config/), [prompts/](prompts/), and [schema/](schema/) | Settings, prompt templates, and Pydantic validation |
| [evaluation/](evaluation/) and [tests/](tests/) | Datasets, reproducible experiments, per-question results, and offline regression tests |

### Regression tests

```bash
python -m pip install pytest
python -B -m pytest -q tests
```

The last regression run passed 87 tests covering index synchronization, query handling, ranking, evidence checks, OCR isolation, image reading, hybrid retrieval, and provider selection. The API tests use a local HTTP simulator. Individual third-party providers may differ in model behavior, supported formats, and quotas.
