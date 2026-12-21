# Evaluating Agentic RAG

The repository includes two regression datasets. A synthetic corpus tests text retrieval. Two public PDFs test both page retrieval and end-to-end question answering. The scripts use separate indexes and leave the application's `data/` directory unchanged.

Run all commands from the repository root after [installing the project](../README.md#quick-start). The retrieval tests need local model weights. Only the end-to-end runs and chunk replays use a chat provider.

## Text retrieval

```bash
python -B -m evaluation.retrieval --output .rag/retrieval.json
```

The script creates an isolated, in-memory Chroma collection. The JSON file records the active settings, aggregate metrics, and each question's candidates, selected sources, and CRAG decision. Omit `--output` to print just the summary. This test makes no chat or web search calls.

### Dataset and comparisons

[corpus.json](corpus.json) contains 16 synthetic passages, each indexed as one record. [queries.jsonl](queries.jsonl) contains 24 Chinese questions. Of 20 answerable cases, six are follow-ups and three need two sources. The remaining four have no supporting passage.

Each record includes an `id`, the original `query`, a fixed human-written `expansion`, and a list of `relevant` passage IDs used only for scoring. An empty list marks an unanswerable question. Follow-ups also include a short `history` and a recorded `standalone` rewrite produced by Codex CLI. The experiment reuses fixed expansions and replays the rewrites to avoid variation between model calls.

| Strategy | What changes |
| --- | --- |
| Historical baseline | Reproduce commit [300b5b8](https://github.com/CCCwx/Agentic-RAG/commit/300b5b8). Retrieve two candidates each for the original question and expansion, then deduplicate. The maximum score decides whether to keep everything, keep the first two in retrieval order, or discard all. The original baseline run checked all 24 candidate lists, selections, and decisions against the earlier graph. |
| Reranking only | Reuse the baseline candidates and apply the current per-document scoring, ordering, filtering, and CRAG decisions. |
| Current pipeline | Also resolve follow-ups and retrieve four results per query using `k` in [config/chroma.yml](../config/chroma.yml). Query wording and retrieval depth both change, so this comparison cannot isolate their individual effects. |

### Results

The [per-question record](results/retrieval.json) lists candidates, selected results in rank order, relevance labels, and CRAG decisions.

| Metric | Baseline | Reranking only | Current |
| --- | ---: | ---: | ---: |
| Mean candidate recall | 95.0% | 95.0% | 100.0% |
| Recall@2 after selection | 75.0% | 90.0% | 97.5% |
| Mean reciprocal rank | 0.80 | 0.95 | 1.00 |
| Context precision | 20/49 | 20/34 | 23/41 |
| Follow-ups with a relevant first result | 3/6 | 5/6 | 6/6 |
| Unanswerable questions with no retained evidence | 4/4 | 4/4 | 4/4 |
| Questions routed to web search | 5/24 | 10/24 | 6/24 |

Recall averages the fraction of labeled passages retrieved per answerable question. Recall@2 considers the first two selected passages. Mean reciprocal rank averages the reciprocal of the first relevant rank, counting a miss as zero. Context precision divides all relevant selections by all selections. Web routing counts `Ambiguous` and `Incorrect` decisions without executing searches.

### Selection rules and limitations

The reranking score is `primary + 0.25 × max(0, expansion − primary)`. Without an expansion, the primary score stands alone. Candidates sort by final score, then primary score, with retrieval order breaking ties. The filter rejects explicit conflicts with the same letter prefix, such as a query for X10 and a passage mentioning only X12. A passage without a model number can still qualify. The rule recognizes codes such as X10 and v4.2 but cannot resolve every alias.

For the synthetic text corpus, the defaults in [config/rag.yml](../config/rag.yml) discard scores below 0.30 and keep up to three results. The retained mean and at least one primary score must both reach 0.70 for a `Correct` decision.

The current pipeline selected all 23 labeled passages and 18 additional passages. In `compare-pressure`, the question asks about thresholds for two versions. The second result describes rated power, pushing the other threshold to third place. This explains how MRR can reach 1.00 while Recall@2 remains below 100%. Deeper retrieval improved recall but reduced precision compared with reranking alone.

## PDF datasets

| Language | Public source | Pages | Question set |
| --- | --- | ---: | --- |
| Chinese | China Meteorological Administration, [China Climate Bulletin 2023](https://www.cma.gov.cn/zfxxgk/gknr/qxbg/202402/W020240223586744867426.pdf) | 66 | [pdf_zh.json](pdf_zh.json) |
| English | National Hurricane Center, [Hurricane Ian](https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf), revised March 12, 2026 | 72 | [pdf_en.json](pdf_en.json) |

```bash
python -m evaluation.download_pdfs
```

The downloader places about 31 MB of source documents in `output/pdf/` and verifies the SHA-256 digest in each question set. It reuses matching files offline and leaves mismatched local files untouched. If the publisher updates a PDF, check its revision and page numbering before evaluating it.

Each language has 12 questions. Reference answers were checked against the original pages. Page numbers start at one and follow PDF file order. When a question names a table, its entries take precedence over conflicting narrative text. The two languages use different documents and questions, so the results do not support a direct comparison of language ability.

## Visual retrieval comparison

```bash
python -B -m evaluation.visual_retrieval zh
python -B -m evaluation.visual_retrieval en
```

The default is 8-bit SigLIP 2 on CPU, with about 382 MB of model files. The optional `--retriever colpali` uses a model of about 5.9 GB. The scripts index each PDF separately and use the original questions without expansion, web search, answer generation, or verification.

The [Chinese results](results/retrieval-siglip2-zh.json) and [English results](results/retrieval-siglip2-en.json) include model revisions, target pages, and selected pages for all three strategies. New runs write to `.rag/pdf-eval/retrieval-{retriever}-{language}.json`.

| Retrieval strategy | Chinese hits@3 | English hits@3 | Overall hits@1 | Overall hits@3 |
| --- | ---: | ---: | ---: | ---: |
| BGE and explicit references | 11/12 | 12/12 | 22/24 | 23/24 |
| SigLIP 2 alone | 2/12 | 5/12 | 3/24 | 7/24 |
| Hybrid | 11/12 | 12/12 | 23/24 | 23/24 |

Text and hybrid retrieval both use BGE, explicit figure and table references, and reranking. They retain up to three chunks, which can share a page. The visual-only strategy selects three pages. Any overlap with the labeled pages counts as a hit. **This metric measures page retrieval.** It gives no credit for reading a number correctly or citing the right cells.

The run encoded 64 distinct Chinese page images and 56 English ones. Hybrid retrieval moved the target for English T2 from second to first. The other 23 selected page sequences stayed unchanged. Explicit references already made many targets easy to locate. At 224×224, whole-page embeddings can confuse similar layouts and small legends. The fusion rules were tuned on these cases, so treat the numbers as regression checks.

## End-to-end PDF evaluation

Choose a provider in the [configuration guide](../README.md#model-configuration) and [.env.example](../.env.example). Codex CLI, Chat Completions APIs, and Gemini support the chat workflow. Image reading and verification use the chat provider by default. Set `RAG_VISION_PROVIDER` to choose a separate one.

Each run indexes the entire PDF, even when `--cases` limits the questions. Web search returns no results to isolate document evidence. The model receives the question and retrieved material. The evaluator keeps the reference answers for scoring. Model calls can send public document content to the selected provider and consume quota. Per-question call counts cover CLI and compatible API requests and exclude indexing and Gemini calls.

### Local OCR with a text API

Configure the API URL, model, and credentials first. In OCR mode the chat service receives text, including recognized strings. The following PowerShell example isolates the OCR run from visual vector search.

```powershell
python -m pip install -r requirements-ocr.txt
$env:RAG_CHAT_PROVIDER = 'api'
$env:RAG_PDF_VISION = 'ocr'
$env:RAG_VISUAL_RETRIEVER = 'disabled'
foreach ($language in 'zh', 'en') {
    $out = ".rag/pdf-eval/api-ocr/$language"
    python -B -m evaluation.pdf_benchmark $language --cases T1 C1 --output $out
    python -B -m evaluation.pdf_benchmark $language --cases T1 C1 --output $out --audit
}
```

### On-demand image reading with hybrid retrieval

This example requires a logged-in Codex CLI with image support. The default concurrency is one question. Use `--jobs 3` for three concurrent questions, or `--cases T1 T2` for a subset.

```powershell
$env:RAG_CHAT_PROVIDER = 'codex'
$env:RAG_VISION_PROVIDER = 'chat'
$env:RAG_PDF_VISION = 'on_demand'
$env:RAG_VISUAL_RETRIEVER = 'siglip2'
python -B -m evaluation.pdf_benchmark zh --jobs 3
python -B -m evaluation.pdf_benchmark en --jobs 3
python -B -m evaluation.pdf_benchmark zh --audit
python -B -m evaluation.pdf_benchmark en --audit
```

### Auditing and replay

- Independent indexes live under `.rag/pdf-eval/index/`. The default run directories are `.rag/pdf-eval/multimodal/zh/` and `.rag/pdf-eval/multimodal/en/`. Use a separate `--output` directory for each configuration and reuse it for the matching audit.
- Per-question files include draft verification history for diagnostics. Keep these files private. The offline `--audit` checks source locations, chunks, and quoted strings and reports page hits and answer counts. Review meaning, values, and units against the reference answers separately.
- To replay one question, select one ID with `--cases` and pass one-based chunk numbers from that run to `--replay-chunks`. The script writes a separate `replay-*.json` file. Changing the parser can change chunk numbers.

## Historical text-only answering baseline

Open the [interactive report](../output/pdf/benchmark.html) locally after downloading the PDFs. Filter by language, question type, or outcome, then expand a question to compare the original answer, expected result, citations, and target pages. The report preserves a historical text-only run. A complete end-to-end score for the current multimodal workflow is still pending.

The historical run used the default text splitter, BGE, Codex CLI, and LangGraph with three questions in parallel. It indexed 167 Chinese chunks and 314 English chunks and made 62 and 61 model calls respectively. Each PDF was evaluated once.

| Question type | Chinese | English | Total |
| --- | ---: | ---: | ---: |
| T · Table values and comparisons | 3/4 | 3/4 | 6/8 |
| C · Figures answerable from labels, captions, or prose | 2/2 | 1/2 | 3/4 |
| V · Questions requiring visual inspection | 0/4 | 0/4 | 0/8 |
| **Fully correct chart and table answers** | **5/10** | **4/10** | **9/20** |
| B · Body-text controls | 1/1 | 1/1 | 2/2 |
| N · Correct abstentions on missing fields | 1/1 | 1/1 | 2/2 |

Manual grading required all requested fields and their relationships to be correct. Abstaining on an answerable question counted as a miss. The first selection reached a target page for 17/20 chart and table questions. English T1 gave the correct values from page 6 but missed the requested table on page 21. Requiring both factual correctness and a target-page citation reduced the score to 8/20. All 17 published quotations matched the cited chunks.

### What went wrong

- **Chinese T3 and English T4.** The Chinese run found Table 3.1 on page 42, but chunk 91 ended before the wind speed and chunk 92 never entered the candidate list. The English run missed page 27, which contained Table 5a. Replaying adjacent source chunks through the same generation and verification nodes resolved both questions. Those diagnostic runs are excluded from the score.
- **English C2.** The caption contained both city names. The first and third checks treated figure number 19 as a measurement missing from the excerpt. The second attempt failed because a chunk boundary cut off the state name. The graph eventually abstained.
- **Visual questions.** Seven of eight reached a target page. The historical text index omitted bar heights, color mappings, and photographic details, so the model lacked the evidence needed to answer.
- **Chinese T4.** Page 41 reported a first-landfall wind speed of 38 m/s for Talim. The table on page 42 listed 35 m/s. The answer followed the requested table but did not mention the discrepancy.

These small datasets support development and regression testing. They do not estimate production costs, real-world accuracy, or performance on an independent test set.
