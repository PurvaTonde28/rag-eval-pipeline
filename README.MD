# RAG System With an Actual Evaluation Pipeline

A retrieval-augmented generation (RAG) system built over a real PDF — with the part most RAG tutorials skip: a hand-labeled evaluation set measuring **retrieval quality**, **answer faithfulness**, and **refusal behavior** across three different chunking strategies.

Most RAG demos stop at "it returns an answer." This project measures whether that answer is any good, and whether chunking strategy actually matters — with numbers to back it up, not just a working chatbot.

---

## What this project actually does

1. Loads a PDF ([LinkedIn Optimization Toolkit](data/), 14 pages) and cleans the extracted text
2. Splits it into chunks **three different ways** — fixed-size, large-chunk, and semantic (embedding-similarity boundaries)
3. Embeds and stores each strategy's chunks in its own ChromaDB collection
4. Retrieves relevant chunks for a question and generates a grounded answer (Groq, `openai/gpt-oss-120b`)
5. **Evaluates all three strategies** against a 20-question hand-labeled eval set, across three dimensions:
   - **Retrieval quality** — did it find the right page(s)?
   - **Faithfulness** — is the generated answer actually grounded in what was retrieved, or did it embellish?
   - **Refusal** — does it correctly say "not in this document" instead of confidently fabricating, on out-of-scope questions?

A Streamlit chat UI (`app.py`) wraps the pipeline — upload a PDF, index it against all three strategies, then chat and pick which strategy answers your question, with source pages shown for every answer.

---

## Results

### Retrieval + faithfulness comparison

| Strategy | Single-page hit@5 | Multi-page recall@5 | Faithfulness (LLM-judged) |
|---|---|---|---|
| Fixed-size | 100.0% | 54.5% | 81.5% |
| Semantic | 100.0% | 58.9% | 85.0% |
| **Large** | 83.3% | **59.9%** | **87.75%** |

*(hit@5 = did the correct page appear anywhere in the top-5 retrieved chunks, for questions answerable from a single page. recall@5 = what fraction of all relevant pages were retrieved, for questions whose answer spans multiple pages. Faithfulness = an LLM judge (Gemini) scoring whether every claim in the generated answer is directly supported by the retrieved context, averaged across all 20 questions.)*

**Note on terminology:** with one labeled ground-truth page per single-page question, "hit@5" is technically a hit-rate, not precision in the strict sense (precision requires knowing *all* relevant chunks, then measuring what fraction of the top-5 are relevant). Named this way deliberately rather than overclaiming a stricter metric.

### What the numbers say

No single strategy wins across the board. Fixed-size and semantic chunking are excellent at simple, single-fact lookups (100% hit rate each) but lose completeness on questions requiring synthesis across multiple pages (~55-59% recall). Large chunking trades a bit of lookup precision for retrieving more complete context per hit — and that same completeness is very likely *why* it also scored highest on faithfulness: less missing context leaves less room for the generator to fill gaps with plausible-but-unstated detail. The retrieval ranking and the faithfulness ranking track each other closely across all three strategies — a consistent pattern, not a coincidence.

**The sharper finding:** faithfulness dips were concentrated in the *same* handful of hard, multi-hop/comparison questions across **all three** chunking strategies — not spread evenly. The judge's reasoning repeatedly flagged the same failure mode: the generator adding a plausible-sounding but unstated example or detail to make an answer feel more complete. This suggests the dominant lever for improving faithfulness on hard questions is **generation-prompt strictness**, not further chunking optimization — a more specific and defensible conclusion than "strategy X won."

### Refusal check (in progress)

Added after feedback that most RAG failures in production aren't "missed the obvious paragraph" — they're confidently answering when the document doesn't cover the question at all. A small out-of-scope eval set (questions that sound plausible for this toolkit but aren't covered by it) tests whether the system correctly declines instead of fabricating.

Early results: 3/3 correct refusals on `fixed_size_chunking` (full sweep across all three strategies in progress, limited by free-tier API quotas — see [Known Limitations](#known-limitations)).

---

## Tech stack

| Component | Choice |
|---|---|
| PDF parsing | PyMuPDF (`fitz`) |
| Text cleaning | Custom regex-based cleaner (Unicode-category-aware, preserves symbols like ×, ÷) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (fixed/large), `SemanticChunker` with local `fastembed` (semantic) |
| Embeddings | Gemini `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` for storage, `RETRIEVAL_QUERY` for search) |
| Vector store | ChromaDB (local, persistent), one collection per chunking strategy |
| Generation | Groq, `openai/gpt-oss-120b` |
| Faithfulness/refusal judge | Gemini `gemini-2.5-flash` |
| UI | Streamlit |

---

## Repo structure

```
├── app.py                          # Streamlit chat UI — index a PDF, pick a strategy, chat
├── pdf_loader.py                   # PDF → page-level Documents
├── cleaner.py                      # Text cleaning
├── chunkers/
│   ├── fixed_size_chunking.py
│   ├── large_chunking.py
│   └── semantic_chunking.py
├── embedding.py                    # Gemini embeddings, batched + rate-limit retry
├── vectordb/chroma_db.py           # ChromaDB storage
├── retriever.py                    # Query embedding + similarity search + key rotation
├── generator.py                    # Groq-based grounded generation
├── rag_pipeline.py                 # End-to-end: load → clean → chunk (×3) → embed → store
├── eval/
│   ├── eval_set.jsonl               # 20 hand-labeled questions (easy/medium/hard)
│   ├── out_of_scope_set.jsonl       # Out-of-scope questions for refusal testing
│   ├── faithfulness_results.jsonl   # Per-question judge scores + reasoning
│   └── faithfulness_summary.csv
├── evaluation/
│   ├── retrieval_eval.py           # hit@5 / recall@5 per strategy
│   ├── faithfulness_eval.py        # LLM-as-judge faithfulness scoring
│   └── refusal_eval.py             # Out-of-scope refusal scoring
├── data/                           # Source PDF
└── requirements.txt
```

---

## How the eval set was built

30 questions were hand-written by reading the source PDF directly — question, answer (in my own words), and ground-truth source page(s) — then trimmed to a 20-question set (4 easy, 8 medium, 8 hard/multi-hop) to fit within free-tier API constraints. Ground truth is labeled by **source page(s)**, not by chunk ID, since each chunking strategy splits the document differently and a chunk-ID label would only be valid for one strategy. Hard questions deliberately require synthesizing information across multiple pages — these are the questions that actually differentiate chunking strategies; easy single-fact lookups mostly don't.

---

## Known limitations

- **Small eval set (20 questions).** Enough to reveal a clear directional pattern, not enough for tight statistical confidence. A production system would need a larger, likely semi-automated labeling pipeline.
- **Refusal eval incomplete** at time of writing, due to Gemini free-tier rate limits (including an unannounced daily quota reduction encountered mid-project). API key rotation across multiple personal accounts was used to work around per-minute limits during development — a reasonable engineering workaround for a portfolio-scale project, not a substitute for a production quota.
- **Judge model is a single LLM (Gemini).** Judge-model bias is a known limitation of LLM-as-judge evaluation; a stronger setup would cross-validate against a second judge model or a larger manual spot-check sample (a small manual spot-check was done during development to sanity-check judge scoring, but not systematically logged).
- **Faithfulness ≠ correctness.** A generated answer can be perfectly faithful to *retrieved* context while still answering the wrong question, if retrieval surfaced the wrong section (observed directly in one case: `large_chunking` on a metrics-tracking question retrieved a different, topically-similar section of the document and generated a faithful-but-incorrect answer). Retrieval quality and faithfulness need to be read together, not as substitutes for one another.

---

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`) with:
```
GOOGLE_API_KEY=...        # used by embedding.py for building the vector store
GEMINI_API_KEY_1=...      # used by retriever.py / faithfulness_eval.py / refusal_eval.py
GEMINI_API_KEY_2=...      # for API key rotation, to work around free-tier rate limits
GEMINI_API_KEY_3=...
GROQ_API_KEY=...
```
`GOOGLE_API_KEY` can be the same value as `GEMINI_API_KEY_1` — it's kept separate because `embedding.py` doesn't rotate keys, while the retrieval/eval scripts do.

Build the vector stores (all three chunking strategies), from the command line:
```bash
python rag_pipeline.py
```

Or run the app directly — it can index a freshly uploaded PDF itself:
```bash
streamlit run app.py
```

Run the evaluations:
```bash
python -m evaluation.retrieval_eval
python -m evaluation.faithfulness_eval
python -m evaluation.refusal_eval
```