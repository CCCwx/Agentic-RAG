# Robust Agentic RAG v2.0

基于 LangGraph 的中英文文档问答助手。把 TXT 或 PDF 放进 `data/`，即可在 Streamlit 中提问、追问、查看引用片段和 PDF 原页。系统对需要检索的回答逐条核验证据，缺少依据时会补查、修订，仍无法核实时拒答。

例如，问「图 3.1 中红色扇区代表哪种灾害？」时，系统可以先按图号找到页面，再把原页交给视觉模型读图。核验阶段会再次附上同一张图片。打开 **查看原文依据**，可以区分图注原文、模型对图像的解读和 OCR 识别文字。

[快速开始](#快速开始) · [架构](#系统架构) · [模型配置](#模型配置) · [PDF 解析与视觉检索](#pdf-解析与视觉检索) · [评测](#benchmark) · [开发接口](#开发接口)

## 快速开始

推荐使用 Python 3.11。在仓库根目录创建独立环境。以下命令适用于 PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

在 macOS 或 Linux 下用 `source .venv/bin/activate` 激活环境，首次配置时将 [.env.example](.env.example) 复制为 `.env`。已有配置可以保留，按需补充变量。

1. **选问答模型。** 默认使用已安装并通过 `codex login` 登录的 Codex CLI。使用兼容 API 或 Gemini 的用户可直接按[模型配置](#模型配置)填写 `.env`，无需安装 CLI。
2. **放入资料。** 支持 UTF-8 编码的 TXT 和 PDF，也会扫描子目录。仓库附带虚构的[星核系统示例](data/test.txt)，可以先用它验证安装。
3. **同步索引并启动。** 首次使用 BGE 向量和重排模型需准备约 1.2 GB 的模型文件。索引和应用分别执行以下命令。

```powershell
python -m rag.vector_store
python -m streamlit run app.py
```

打开终端显示的本地地址，试问「星核系统设计的能量转换效率是多少？」再追问「它采用了哪两种能源？」

修改资料或索引配置后，重新同步并重启应用。首次检索也会自动同步。

## 系统架构

[app.py](app.py) 负责对话界面和会话历史，[agent/corrective_graph.py](agent/corrective_graph.py) 编排实际问答流程。文档解析和索引同步在检索前完成。生成、核验和效用评估分别调用模型。

```mermaid
flowchart TD
    Q["用户问题和历史"] --> R{"需要检索吗？"}
    R -->|否| Chat["直接回答并评估是否有用"]
    Chat -->|通过| Plain["返回普通回复"]
    Chat -->|未通过| Stop["说明资料不足或无法核实"]
    R -->|是| Prep["补全追问，生成最多一个扩展问题"]
    Prep --> Local["BGE 文本检索、编号定位、可选视觉检索"]
    Local --> Rank["重排、排名融合与 CRAG 筛选"]
    Rank -->|强证据或指定编号命中| Evidence["汇集原始证据和来源"]
    Rank -->|证据弱或缺失| Web["尝试网页补搜并保留可用本地证据"]
    Web -->|有资料| Evidence
    Web -->|没有资料| Stop
    Evidence --> Read["摘取原文或读取表格、OCR、原页图像"]
    Read --> Draft["生成逐项陈述"]
    Draft --> Check{"每一项都有证据支持吗？"}
    Check -->|全部支持| Useful{"回答解决了问题吗？"}
    Check -->|矛盾| Revise["按原文和核验反馈修订"]
    Check -->|缺证据| More["至多一次本地补查"]
    More --> Revise
    Revise --> Draft
    Check -->|核验失败或次数用尽| Stop
    Useful -->|是| Done["返回带编号引文的回答"]
    Useful -->|新检索词| Local
    Useful -->|相近检索词| Web
    Useful -->|次数用尽| Stop
```

### 从文档到候选证据

| 环节 | 实现与默认行为 |
| --- | --- |
| 文档同步 | [VectorStoreService](rag/vector_store.py) 递归扫描资料，使用内容、来源和位置生成片段 ID。对照 Chroma 中的实际 ID 写入新增片段，确认成功后再清理过期记录。 |
| 文本索引 | [BGE small zh v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 在本地生成 512 维归一化向量。正文默认按 500 字符分块、重叠 200 字符。表格按完整行分组，单行可能超过此长度。 |
| 检索问题 | [查询准备](rag/query.py) 在有历史时补全指代，保留原问题供生成。独立问题与可选扩展问题各召回 4 条。显式图表号、封面会触发额外定位，结构化片段入选时可额外召回正文。 |
| 重排和融合 | [BGE reranker base](https://huggingface.co/BAAI/bge-reranker-base) 对候选批量打分。启用视觉检索后，独立问题也会检索页面图像，通过倒数排名融合（RRF）合并两路结果。同一页只贡献一次视觉排名。 |
| 证据选择 | [CRAG](rag/crag.py) 过滤明确的型号或版本冲突，优先保留匹配的图表编号，默认最多保留 3 条。视觉命中可让缺少图注的页面进入读图环节。 |

普通文本候选的重排分数为 `主问题分数 + 0.25 × max(0, 扩展问题分数 − 主问题分数)`。默认过滤低于 0.30 的文本候选。图表编号和视觉候选有单独的保留规则。视觉相似度只用于检索，不能代替事实依据。

| CRAG 判断 | 条件 | 下一步 |
| --- | --- | --- |
| `Correct` | 入选平均分达到 0.70，且至少一条主问题分数达到 0.70 | 使用本地资料 |
| `Ambiguous` | 有入选资料，未同时满足上面两个条件 | 保留本地证据，尝试补搜 |
| `Incorrect` | 没有候选通过筛选 | 尝试网页搜索，无资料则拒答 |

明确指定的图表编号命中时跳过首轮网页补搜。可在 [config/chroma.yml](config/chroma.yml) 调整分块和召回深度，在 [config/rag.yml](config/rag.yml) 调整模型版本、入选上限、阈值和扩展权重。

### 证据追踪与逐项事实核验

1. [证据记录](rag/evidence.py) 保存稳定 ID、来源、页码、片段位置和原始内容。正文优先摘取可逐字匹配的引文，摘取失败则使用原文。表格、OCR 和图像解读保留类型标记。只用于搜索的图片描述不能直接充当引文。
2. [生成与核验](rag/verification.py) 把草稿拆成最多 20 条独立陈述，批量核验每一项。每项必须有且仅有一个结论。程序检查证据 ID、引文是否存在、测量数字是否被引文覆盖，以及图表编号是否对应。图号不会被当作测量值。
3. `SUPPORTED` 需要支持性引文，`CONTRADICTED` 需要反证引文并触发修订，`NOT_ENOUGH_INFO` 可触发一次本地补查。每个问题最多因核验失败修订两次。空草稿、无效核验结果或耗尽次数都会停止发布草稿。
4. 全部通过后再评估回答是否解决问题。效用检查最多触发两次重新检索。新旧扩展问题的相似度达到 0.9 时转向网页补搜，其他情况重新检索本地库。通过后由程序绑定引文编号。

闲聊和仅依赖对话历史的问题直接进入生成与效用检查，不做资料核验。逐字匹配能防止引用不存在的内容，语义对应、单位、否定词和图像读数仍可能判断错误。关键数值请对照原页。

## 模型配置

[model/factory.py](model/factory.py) 分别选择问答和读图后端。系统环境变量优先于 `.env`，未设置的选项使用项目默认值。更换配置后重启进程。项目不会在不同服务商之间自动切换。

| 使用场景 | `RAG_CHAT_PROVIDER` | `RAG_PDF_VISION` | `RAG_VISION_PROVIDER` |
| --- | --- | --- | --- |
| 已登录的 Codex CLI，默认方案 | `codex` | `on_demand` | `chat` |
| 本地或第三方多模态 API | `api` | `on_demand` | `chat` |
| 纯文本 API 加本地 OCR | `api` | `ocr` | 不调用 |
| 文本与读图分别用两个接口 | `api` | `on_demand` | `api` |
| CLI 问答，API 读图 | `codex` | `on_demand` | `api` |
| Gemini 问答并读图 | `gemini` | `on_demand` | `chat` |

### Codex CLI 与 Gemini

- **Codex CLI** 使用 `codex exec` 和当前用户的登录状态。每次调用使用独立临时目录、只读沙箱，禁用 shell、插件、应用和内置网页搜索。可设置 `CODEX_BIN` 指定可执行文件，或用 `RAG_CODEX_MODEL` 覆盖 CLI 默认模型。该方式面向本地单用户使用，会消耗账号额度。
- **Gemini** 设置 `RAG_CHAT_PROVIDER=gemini` 和 `GOOGLE_API_KEY`。可用 `RAG_GEMINI_MODEL` 覆盖 [config/rag.yml](config/rag.yml) 中的模型名。按需读图时需选择支持图像输入的模型。

### 兼容 Chat Completions 的 API

下面的 `.env` 示例使用本机服务。替换地址和模型名即可连接其他服务，按需填写 `RAG_API_KEY`。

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

[HTTP 适配器](model/compatible.py) 会在根地址后追加 `/chat/completions`，使用可选的 Bearer 密钥，读取非流式响应中的 `choices[0].message.content`。读图模型还需接受 `image_url` 中的 PNG 数据 URL。仅支持文本时改用 `ocr` 或 `disabled`。

| `RAG_API_FORMAT` | 适用接口 |
| --- | --- |
| `json_object` | 支持 JSON 模式，默认值 |
| `json_schema` | 支持严格 JSON Schema |
| `prompt` | 不支持 `response_format`，由提示词约束输出 |

三种模式都会在本地用 Pydantic 验证结构化结果。独立读图时设置 `RAG_VISION_PROVIDER=api` 和 `RAG_VISION_API_MODEL`。同一 API 根地址默认继承问答接口参数。切换到不同的 `RAG_VISION_API_BASE_URL` 时，按需单独提供 `RAG_VISION_API_KEY`、`RAG_VISION_API_FORMAT` 和 `RAG_VISION_API_TIMEOUT`，不会转发问答服务的密钥。

## PDF 解析与视觉检索

**页面如何进入证据库**由 `RAG_PDF_VISION` 控制。**如何找到相关页面**由 `RAG_VISUAL_RETRIEVER` 控制。默认先检索正文、图注和表格，遇到相关图片才读取原页。两项设置都可覆盖 [config/chroma.yml](config/chroma.yml)。

### 解析与读图

[PDF 解析器](rag/pdf_ingestion.py) 用 PyPDFLoader 读取正文，用 pdfplumber 识别图注和有边框的表格。表格片段重复表头，在表头匹配时延续前页的表号。PDFium 将选中的页面渲染为 PNG，保留图例和邻近标注。

| `RAG_PDF_VISION` | 建库阶段 | 问答与核验 |
| --- | --- | --- |
| `on_demand`（默认） | 本地抽取文字、表格和图注，缓存相关原页 | 每次最多选两张原页做针对问题的解读。核验视觉陈述时再次附上原图。 |
| `index` | 额外调用视觉模型，生成可检索的页面描述 | 按问题重新读图并核验。适合缺少图注的资料，建库时可能逐页产生模型费用。 |
| `ocr` | [RapidOCR](rag/ocr.py) 在 CPU 上识别文字，保存位置、置信度和原页预览 | 只以文字核验，不向问答或视觉服务发送图片。 |
| `disabled` | 仅抽取正文、表格和图注，不渲染图片 | 不读图，同时禁用视觉向量检索。 |

使用 OCR 前执行 `python -m pip install -r requirements-ocr.txt`。OCR 能补充扫描件里的字符，难以判断颜色、柱高和照片细节。无边框或合并单元格较多的表格可能错位。按需读图失败时系统会尝试使用已有文本，核验需要的原图缺失时停止发布该草稿。

### 可选视觉索引

| `RAG_VISUAL_RETRIEVER` | 额外模型文件 | 运行方式 |
| --- | ---: | --- |
| `disabled`（默认） | 0 | 只用 BGE 和图表编号找候选，仍可按需读图 |
| `siglip2` | 约 382 MB | [SigLIP 2 ONNX](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/tree/main/onnx) 在 CPU 上运行。图像编码器为 UINT8，文本编码器为 INT8，比较 768 维归一化向量的余弦相似度。 |
| `colpali` | 约 5.9 GB | [ColPali](https://huggingface.co/vidore/colpali-v1.3-hf) 生成多向量，按查询中每个词元与页面局部向量的最大相似度求和。需匹配的 PyTorch 和 torchvision，`RAG_VISUAL_DEVICE` 可设为 `auto`、`cpu` 或 `cuda`。 |

普通笔记本建议先试 `siglip2`。它按 224×224 的整页图像找候选，细小图例可能丢失，读数仍应回到原页。ColPali 与 BGE 同时驻留可能耗尽 8 GB 显存，本仓库的轻量对照实验未覆盖 ColPali。

[视觉索引](rag/visual_index.py) 对有图像、图注、表格或 OCR 记录的渲染页按内容去重，缓存为 FP16 数组。每次同步只保留当前资料的检索成员。查询时逐页精确打分，耗时会随可检索页数增长。OCR 模式只允许利用视觉排名找回可用的文字记录。

### 可选服务与数据边界

| 组件 | 配置及数据流 |
| --- | --- |
| 网页补搜 | 配置 `BRIGHT_DATA_API_KEY` 并安装 Node.js 后，[MCP 客户端](mcp_server.py) 使用 `npx` 启动 Bright Data 工具。每个查询最多采用三条搜索摘要。核验依据是摘要，来源网址可供人工复核。 |
| PostgreSQL | 设置 `DATABASE_URL` 后，应用尝试创建 `conversation_memory` 表，按 `thread_id` 加载最近 50 条消息，保存用户问题和最终回复文本。无法连接时使用当前 Streamlit 会话。新会话会创建新 ID。 |
| 问答服务 | 会接收当前阶段所需的问题、历史、证据和 OCR 文字。搜索可能包含由历史补全的主体。若启用读图，所选视觉服务还会收到完整页面、相关文字和待核验陈述。 |
| 本机文件 | 模型位于 `checkpoints/`，Chroma、版面和视觉索引位于 `.rag/index/`，原页及机器解读位于 `.rag/pdf-assets/`。旧版 `chroma_db/` 和 `md5.text` 不参与当前索引同步。删除原文后旧缓存仍可能留在磁盘。 |

需要本地处理时，先准备所需权重，使用本地兼容 API，并关闭外部搜索、远程读图和远程数据库。仅启用本地 OCR 仍可能把文字发给远程问答服务。请保护 `.env`、原始资料、缓存、终端输出和日志。

## Benchmark

仓库使用两套自建回归数据。第一套检查文本证据能否找全，第二套用两份公开 PDF 检查目标页定位和图表问答。**找对页、引文能匹配、回答事实正确是三个独立指标。** 这些题用于开发调参，尚无独立留出集。

### 1. 文本检索与 CRAG

[16 段模拟资料](evaluation/corpus.json) 配 [24 道中文问题](evaluation/queries.jsonl)。20 道有依据，其中 6 道追问、3 道需要两份证据。另有 4 道无答案题。测试回放固定扩展词和追问补全，使用内存 Chroma，不调用聊天和搜索服务。

| 策略 | 候选平均召回率 | Recall@2 | MRR | 追问首条命中 | 入选证据精确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史版本 [300b5b8](https://github.com/CCCwx/Agentic-RAG/commit/300b5b8) | 95.0% | 75.0% | 0.80 | 3/6 | 20/49 |
| 相同候选，仅更换重排与过滤 | 95.0% | 90.0% | 0.95 | 5/6 | 20/34 |
| 当前策略，含追问补全与更深召回 | 100.0% | **97.5%** | **1.00** | **6/6** | 23/41 |

Recall@2 取有答案问题前两条入选片段覆盖标注资料的平均比例。MRR 只看第一条相关资料的位置。当前策略在 4 道无答案题中都清空了本地证据，但仍有 18 条入选资料未标注为相关。详见[逐题候选与决策](evaluation/results/retrieval.json)。

### 2. 中英文 PDF 目标页检索

| 题集 | 公开文档 | 页数 | 题数 |
| --- | --- | ---: | ---: |
| [中文](evaluation/pdf_zh.json) | 中国气象局[《中国气候公报（2023）》](https://www.cma.gov.cn/zfxxgk/gknr/qxbg/202402/W020240223586744867426.pdf) | 66 | 12 |
| [英文](evaluation/pdf_en.json) | 美国国家飓风中心 [Hurricane Ian](https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf) | 72 | 12 |

每份题集包含 4 道表格题、2 道可由图注或文字回答的图表题、4 道需要观察原图的题、1 道正文对照和 1 道缺失字段题。按文档独立建库，使用原问题，不做扩写和联网补搜。共编码 120 张不同的页面图像。

| 检索策略 | 中文前 3 命中 | 英文前 3 命中 | 合计首位命中 | 合计前 3 命中 |
| --- | ---: | ---: | ---: | ---: |
| BGE 文本和图表编号 | 11/12 | 12/12 | 22/24 | 23/24 |
| SigLIP 2 单路 | 2/12 | 5/12 | 3/24 | 7/24 |
| BGE 与 SigLIP 2 混合 | 11/12 | 12/12 | **23/24** | **23/24** |

文本和混合策略看前三个入选片段，视觉单路看前三个页面。任一结果位于标注页即命中。混合检索只将英文 T2 从第二位提升到首位，前三命中总数保持不变。很多题含明确图表编号，这组结果不足以证明视觉检索普遍优于文本检索。可核对[中文逐题页码](evaluation/results/retrieval-siglip2-zh.json)与[英文逐题页码](evaluation/results/retrieval-siglip2-en.json)。

### 3. 历史图表问答基线

引入原页读图前，纯文本流程在 20 道图表题中首轮找到目标页 **17/20**，事实完整答对 **9/20**，同时引用标注页 **8/20**。表格题答对 6/8，图文互证题 3/4，纯视觉题 0/8。另有两道正文题答对，两道缺失字段题正确拒答。17 条最终引文都匹配到原文。

这是早期流程的人工评分。**当前多模态版本尚无完整的 24 题端到端准确率。** 下载两份 PDF 后用浏览器在本地打开[历史逐题报告](output/pdf/benchmark.html)，可查看问题、标准答案、模型回复和原页链接。

### 复现评测

在仓库根目录运行以下命令。前两组仅运行检索，首次使用需联网准备模型或公开资料。PDF 下载脚本使用题集记录的 SHA-256 校验版本，不修改应用的 `data/`。

```bash
python -m evaluation.retrieval --output .rag/retrieval.json
python -m evaluation.download_pdfs
python -m evaluation.visual_retrieval zh
python -m evaluation.visual_retrieval en
```

如需测试完整问答，先按[模型配置](#模型配置)选择服务。以下示例只跑两道中文题并离线审计引文。运行问答会使用模型额度，审计只核对来源、片段和引文，事实正确性需另行复核。

```bash
python -m evaluation.pdf_benchmark zh --cases T1 V1 --output .rag/pdf-eval/demo-zh
python -m evaluation.pdf_benchmark zh --cases T1 V1 --output .rag/pdf-eval/demo-zh --audit
```

省略 `--cases` 运行对应语言的全套题，改用 `en` 可运行英文题集。不同配置请使用独立输出目录。[评测说明](evaluation/README.md) 收录打分口径、失败案例、OCR 对照、指定片段重放和审计方法。

## 开发接口

```python
from agent.corrective_graph import run_rag_events

for event in run_rag_events("星核系统的能量转换效率是多少？", thread_id="demo"):
    if event["type"] == "progress":
        print(event["label"])
    else:
        print(event["answer"])
        for source in event["sources"]:
            print(source["number"], source["location"], source["quote"])
```

- `run_rag_events` 输出阶段进度和一个最终事件。最终事件包含带编号的 `answer`、结构化 `sources` 和可存入对话历史的 `history_text`。原始 `page` 和 `chunk_index` 从 0 开始，界面显示从 1 开始。
- `run_rag` 返回含参考资料的完整字符串。`run_rag_stream` 以文本形式输出阶段和最终结果。多轮调用方通过 `chat_history` 显式传入 `role`、`content` 消息列表。
- 图内部的 `document_scores`、`evidence` 和 `verification_history` 可用于诊断。Streamlit 只展示进度与最终结果，未通过核验的草稿不会写入对话历史。

### 代码导航

| 路径 | 职责 |
| --- | --- |
| [app.py](app.py) · [agent/](agent/) | Streamlit、LangGraph 主流程和可选网页补搜 |
| [model/](model/) | CLI、HTTP、Gemini 选择，BGE、SigLIP 2、ColPali 和本地权重 |
| [rag/](rag/) | 文档解析、索引同步、CRAG、证据追踪、视觉解读与核验 |
| [utils/](utils/) | 候选合并、重排、摘录、结构化调用重试和 PostgreSQL 记忆 |
| [config/](config/) · [prompts/](prompts/) · [schema/](schema/) | 参数、提示词和 Pydantic 输出约束 |
| [evaluation/](evaluation/) · [tests/](tests/) | 题集、可复现实验、逐题结果和离线回归测试 |

### 回归测试

```bash
python -m pip install pytest
python -B -m pytest -q tests
```

本次回归通过 87 项测试，覆盖索引同步、查询与排序、证据校验、读图和 OCR 隔离、视觉融合及后端切换。兼容 API 测试使用本地模拟 HTTP 服务，未验证每一家第三方服务的实际模型与额度。
