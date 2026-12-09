# Research Insight Agent: AI Research for Business Decisions

**Break Through Tech AI Studio · KPMG Challenge Project · Team 1J · Fall 2026**

Consultants get asked about AI all the time, but the answers are buried in hundreds of new research papers every week, written for scientists. The Research Insight Agent reads that research for them. A consultant asks a business question, and the agent finds the most relevant recent papers, summarizes what they found, and writes a short business brief with citations, an evidence rating and caveats, so every claim can be checked.

---

## 👥 Team Members

| Name | GitHub Handle | Contribution |
|---|---|---|
| Jenna Hunte | @jehunte | Break Through Tech Coach |
| Grace Zhou | @grcezh8 | LanceDB vector store, corpus workflow, token compression, market research feature |
| Chythra Malapati | @chythram1 | Automated paper download, end-to-end pipeline, web app, client projects |
| Thania Manik | @niaromauli | Combined retriever, retrieval evaluation and relevance labels, industry applications |
| Lakshmee Harivanam | @sonu-h | Summarization prompt, summary evaluation, POC Starter |
| Alena Patel | @alenakpatel | Chunking, embedding model comparison, EDA |
| Olivia | @oliiviiak | Hybrid search, deduplication and reranking, citations, comments |
| Liva | @livarhassan-arch | RAG pipeline, workflow testing |
| Abdullah Al Muthasim | @abdullahalmuthasim | Query rewriter and retrieval benchmark, gold-standard briefs, failure analysis, storage for adaptations, pilot plans and comments |

---

## 🎯 Project Highlights

- Built a **retrieval-augmented generation (RAG) agent** that answers business questions from recent arXiv AI research, with every claim cited to a paper.
- Indexed **more than 10,000 recent AI papers**, refreshed automatically three times a week.
- Chose the **LanceDB combined retriever** after comparing three search methods: it ranked every expected paper first, was about **9× faster** than our first version and used an **8× smaller** index (`evaluation/results/retriever_comparison.md`).
- Built a **consultant web app**: briefs for different audiences, a Library, client projects, a review queue, industry applications, a pilot plan builder, a market scan from SEC filings, and notes/slides you can download as PowerPoint.
- Tested the system with **benchmark questions, human-written gold-standard briefs, a failure-case catalog and automatic citation checks**.

---

## 🧭 How It Works

```
Business question
  -> Search more than 10,000 arXiv papers (keyword + meaning search, top 5 papers)
  -> Step 1: research summary (Objective, Methodology, Key Findings, Limitations), cited by paper ID
  -> Citation check: every cited paper must have been retrieved
  -> Step 2: business brief (Bottom Line, Why It Matters, What To Do, Evidence Strength, Caveat, Sources)
  -> Saved to the Library, reviewed in the Review Queue
```

**What the web app can do**

- **Ask a question** and choose the audience: Executive, Risk & compliance, or Technical lead.
- **Library:** every saved brief, with filters for audience, status, evidence level, date and project. Opening a saved brief costs no AI calls.
- **Projects:** organize briefs by client; briefs asked inside a project are tailored to that client.
- **Review Queue:** every brief starts as "Awaiting review" until a reviewer approves it or requests changes.
- **Follow-up questions** and **rewrite for another audience**, using the saved summary.
- **Industry applications:** how the research could apply in a chosen industry.
- **POC Starter:** pick a use case, answer a few questions, and get an editable pilot checklist that is saved.
- **Market scan:** what public companies say in their SEC filings about the technology, and where that points to growth.
- **Present (notes/slides):** turn a brief into a slide outline with speaker notes and likely audience questions, for a chosen audience and talk length, optionally including a saved pilot plan or market scan. Download it as PowerPoint.

---

## 👩🏽‍💻 Setup and Installation

You need **Python 3.12 or newer** and a free **NVIDIA API key** from [build.nvidia.com](https://build.nvidia.com).

**1. Get the code and install packages**

```bash
git clone https://github.com/Break-Through-Tech/KPMG-1J-ai-research-intelligence-agent-for-business-insight-translation.git
cd KPMG-1J-ai-research-intelligence-agent-for-business-insight-translation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run `pip install -r requirements.txt` again whenever you pull new changes, since new features can add packages (for example `python-pptx` for Download PowerPoint).

**2. Download the papers and the search index**

```bash
./scripts/get_latest_data.sh
```

This downloads the latest published papers and search index (about 2.5 GB) into `data/papers_clean.parquet` and `data/index/`. You only need it once: after that the app keeps itself up to date (it downloads newer data when it starts, and the **Check for new data** link under the search box updates it while it runs). You can skip this step too and let the first start download everything. To build the index yourself instead (one time, about 20 minutes), see `src/pipeline/README.md`, Setup.

**3. Set your API key**

```bash
export NVIDIA_API_KEY="your-key-here"
```

On a Mac, copy the key and run `export NVIDIA_API_KEY="$(pbpaste)"` so it never appears on screen. You can also put `NVIDIA_API_KEY=...` in a `.env` file in the repo root (it is git-ignored). For the Market tab, also set `SEC_USER_AGENT` (see `src/app/README.md`).

**4. Run the web app**

```bash
python -m src.app --provider nvidia
```

Wait for `Uvicorn running on http://127.0.0.1:8000`, then open **http://127.0.0.1:8000**. Press **Control + C** to stop. In a new terminal window, run `source .venv/bin/activate` and set the key again.

**Run the tests** (no API key needed):

```bash
python -m pytest -q
```

**Ask one question from the command line instead:**

```bash
python -m src.pipeline.cli "Can an AI model's step-by-step reasoning be trusted?" --provider nvidia
```

---

## 🏗️ Project Overview

This project was completed for the **Break Through Tech AI Studio** with **KPMG** as our Challenge Advisor company.

**The problem:** AI research moves faster than anyone can read. Consultants need answers grounded in the latest evidence, but papers are long and technical, and clients need plain business language.

**Our goal:** an agent that turns the newest AI research into short, trustworthy business briefs, with sources that can be checked, a clear evidence rating, and a human review step before anything reaches a client.

---

## 📊 Data Exploration

**Source:** recent AI research papers from [arXiv](https://arxiv.org), category `cs.AI`, pulled through the arXiv API with the PDFs. Papers are often cross-listed in Vision, Machine learning, Language, Security, Robotics and more.

**Size:** more than 10,000 papers, about 320,000 searchable passages. The corpus grows with every scheduled update; the app header shows the current count.

**Structure:**

| File | Format | One row per | Main fields |
|---|---|---|---|
| `data/papers_clean.parquet` (about 670 MB) | Parquet | paper | `arxiv_id`, `title`, `abstract_clean`, `authors`, `primary_category`, `categories`, `published_date`, `body_text`, `sections`, word and token counts, `quality_issues`, `is_usable` |
| `data/chunks.parquet` | Parquet | passage | `chunk_id`, `paper_id`, `section`, `section_type`, `text`, plus the paper's title, date and categories for citing and filtering |
| `data/index/` | LanceDB | passage / paper | a 384-dimension vector for each passage and for each paper's title and abstract, with a keyword index on the passage text |

Both files and the index are published as a GitHub release, so nobody has to rebuild them.

**Preparation**

1. **Ingestion** (`src/ingestion`): a GitHub workflow downloads new papers every Monday, Wednesday and Friday, extracts the PDF text and publishes the dataset as a GitHub release.
2. **Preprocessing** (`src/preprocessing`): removes boilerplate, normalizes text and labels sections (results, limitations, conclusion...).
3. **Chunking** (`src/chunking`): splits each paper into small passages by section.
4. **Embedding and indexing** (`src/vectorizing`, `src/indexing`): turns each chunk into a vector with `BAAI/bge-small-en-v1.5` and stores it in LanceDB.

**Assumptions:** we use only `cs.AI` papers (including their cross-lists), keep the newest version of each paper, and treat a paper with a nearly empty body as unusable rather than guessing at its text.

**What the EDA showed** (`notebooks/eda_corpus.ipynb`, on an early sample of 160 papers; see `notebooks/README_eda_comparison.md`):

- **Every paper had markdown headings**, so we split papers by section instead of fixed-size windows. That also lets the summary step pull each paper's results and limitations passages.
- **References and appendices are almost half the text.** Left in, they would crowd search results with citation lists, so they are removed from the searchable body.
- **Raw PDF text is noisy:** about 22 repeated header, footer and page-number lines per paper, plus HTML tags and picture placeholders. Preprocessing strips them before chunking.
- **The corpus is broader than "AI":** most papers are `cs.AI`, but many are primarily Vision, Machine learning or Language papers, which is why the app offers topic filters.

![Share of cleaned text by section type](reports/figures/section_type_share.png)

*Share of characters by section type. Grey sections (appendix, references, front and back matter, acknowledgments) are left out of the searchable text; together, appendices and references are about 45% of a paper.*

![Primary category of the sample papers](reports/figures/primary_categories.png)

*Primary arXiv category of the 160 sample papers. `cs.AI` leads, but Vision (`cs.CV`), Machine learning (`cs.LG`) and Language (`cs.CL`) are common too.*

---

## 🧠 Model Development

**Search.** We compared three retrievers on the same benchmark (`evaluation/compare_retrievers.py`). The final choice, `lance-combined`, combines a title/abstract search with a hybrid (keyword + vector) chunk search and merges them with reciprocal rank fusion. It removes duplicate papers and adds each paper's most relevant results and limitations passages.

**Query rewriting.** We built a rewriter that turns business-style questions into research-style search queries (`src/rag/query_rewriter.py`) and compared search results with and without it on the benchmark (`src/evaluation/run_retrieval_benchmark.py`). The web app currently searches with the question as typed.

**Language model.** NVIDIA Nemotron Ultra (`nvidia/nemotron-3-ultra-550b-a55b`) writes the summary and the brief. The app also supports Groq, Gemini and OpenAI with `--provider`.

**Prompts.** Two-step prompting: a few-shot research summary that may only use the retrieved papers (`src/summarization`), then a business brief that may only use that summary (`src/translation`).

**Token usage.** We tried a compressor that shortened the paper text and shorter summary instructions. Both made answers slower without saving tokens overall, and the shorter instructions misstated a number, so both were removed (see `src/pipeline/README.md`).

---

## 📈 Results & Key Findings

| Retriever | Expected paper in top 5 | Mean reciprocal rank | Precision (labelled results) | Seconds per query |
|---|---|---|---|---|
| chroma-combined (first version) | 8/12 | 0.542 | 0.846 | 0.295 |
| lance | 8/12 | 0.431 | 0.806 | 0.036 |
| **lance-combined (final)** | **8/12** | **0.667** | **0.897** | **0.034** |

- The ranking method mattered more than the database: adding the title/abstract ranking improved results the most.
- The two missed questions look like gaps in our answer key: the papers ranked above the expected ones were on-topic.
- The failure-case catalog (`evaluation/results/task8_failure_cases.md`) documents irrelevant retrievals, sensitivity to question wording and noisy chunks, with causes and fixes.
- Compressing the input saved few tokens and made answers longer (`evaluation/results/context_compression_llm.csv`).

See `evaluation/README.md` for every result file.

---

## 📁 Repository Guide

| Folder | What it does |
|---|---|
| `src/ingestion` | Downloads new arXiv papers and extracts their text |
| `src/preprocessing` | Cleans text and labels paper sections |
| `src/chunking` | Splits papers into passages |
| `src/vectorizing`, `src/indexing` | Embeds passages and builds the LanceDB index |
| `src/rag` | Search: retrievers and the query rewriter |
| `src/summarization` | Research summary prompt |
| `src/translation` | Business brief, follow-up, industry, POC and market prompts |
| `src/pipeline` | Runs search → summary → brief, plus the LLM client |
| `src/market` | SEC EDGAR client and market scan logic |
| `src/app` | The consultant web app and saved data |
| `src/evaluation` | Gold-standard briefs and the retrieval benchmark script |
| `evaluation` | Benchmark questions, comparison scripts and results |
| `notebooks` | EDA notebooks |
| `tests` | Automated tests (`python -m pytest -q`) |

Each folder under `src/` has its own README with details.

### Code highlights

| File | Key function or class | What it does |
|---|---|---|
| `src/ingestion/pipeline.py` | `run_pipeline()` | Fetches new arXiv papers, downloads the PDFs, extracts the text and saves the dataset |
| `src/preprocessing/pipeline.py` | `run_preprocessing()` | Removes duplicates and boilerplate, labels sections and flags broken papers |
| `src/chunking/chunker.py` | `chunk_paper()` | Splits a paper's sections into overlapping passages of up to 512 tokens |
| `src/indexing/store.py` | `update_index()`, `prune_old_versions()` | Embeds new passages into LanceDB and keeps the published index small |
| `src/rag/lance_retriever.py` | `LanceCombinedRetriever.search()`, `rrf_merge()` | Title/abstract search plus hybrid passage search, merged with reciprocal rank fusion |
| `src/summarization/prompts.py` | `build_summarization_prompt()` | The research summary prompt: cite paper IDs, use only the retrieved text |
| `src/translation/prompts.py` | `build_business_prompt()` | Turns the summary into the business brief for the chosen audience and client |
| `src/pipeline/pipeline.py` | `answer_query()`, `check_citations()`, `run_benchmark()` | Search → summary → brief, the citation check, and the benchmark runner |
| `src/pipeline/llm.py` | `LLM` | One client for Groq, NVIDIA, Gemini and OpenAI, with rate-limit retries |
| `src/app/server.py` | `create_app()` | The FastAPI web app and its routes |
| `src/app/checks.py` | `run_checks()` | Review checks on every brief: citations, template, evidence level |
| `src/market/scan.py` | `gather()`, `check_scan()` | Collects SEC filings for a market scan and checks the result against them |
| `src/app/present.py`, `present_pptx.py` | `check_deck()`, `build_pptx()` | Checks a slide outline against its sources and builds the PowerPoint file |

---

## 💬 Discussion and Reflection

**What worked**

- **Grounding everything in retrieved text.** Every step may only use what came before it (papers → summary → brief), and simple rule-based checks catch citations to papers that were never retrieved. This made the output trustworthy enough to review instead of rewrite.
- **Measuring before choosing.** Comparing three retrievers on the same benchmark showed that how papers are ranked mattered more than which database we used, and it gave us a clear reason to switch to LanceDB.
- **Trying ideas and removing them when the numbers said so.** The context compressor looked like an easy cost saving, but testing showed answers got slower and one number was misstated, so we took it out.

**What didn't work, and why**

- **Free API limits shaped the design.** A full summary prompt is 9,000 to 12,000 tokens, more than Groq's free tier allows per minute, so we added support for several providers and retries that respect each provider's limits.
- **The automatic corpus update stopped publishing** once the search index passed GitHub's 2 GB limit for a release file. The index was keeping every older copy of itself; deleting old versions after each update brought it from 2.3 GB to about 0.8 GB.
- **Our answer key aged.** Expected papers for two benchmark questions were chosen from a smaller corpus, and newer on-topic papers now rank above them. A benchmark on a growing corpus needs regular review.
- **Answer quality is only partly measured.** Search quality and citations are checked automatically, but full answers are reviewed by hand, and only about a quarter of search results have relevance labels.

**How we worked**

- **We prioritized.** Building every feature we brainstormed wasn't realistic in one semester, so we ranked ideas by value to a consultant and built the core research-to-brief flow first. The Library, projects, review queue, POC Starter, market scan and presentations came after that flow was reliable.
- **Separate branches and pull requests** let each of us build and test a part on our own (ingestion, retrieval, prompts, evaluation, app features) without breaking the shared `main` branch. Automated tests on every pull request caught problems before they were merged.
- **Presenting our work at every meeting** kept everyone up to date, surfaced problems early, and pushed the project forward week by week.

---

## 🚀 Next Steps

- Save AI-generated industry use cases, constraints and considerations automatically.
- Show the reasoning and citations behind each pilot checklist step.
- Label the remaining search results to make the evaluation numbers more reliable.
- Keep testing ways to lower cost per question, now focusing on answer length.

---

## 📝 License

This project is licensed under the [MIT License](LICENSE): anyone may use, copy, modify and share the code, provided the license notice is kept.

---

## 🙏 Acknowledgements

Thank you to **KPMG** for the challenge and guidance, to our AI Studio coach **Jenna Hunte**, and to **Break Through Tech**. Research papers come from [arXiv](https://arxiv.org); company filings from [SEC EDGAR](https://www.sec.gov/edgar).
