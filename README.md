# Financial Research Assistant with Advanced RAG

A retrieval-augmented generation (RAG) system that answers analyst questions from SEC filings (10-K, 10-Q, 8-K) with page citations, built and evaluated on **FinanceBench**: 150 expert-written questions over 84 filings (12,013 pages), each with a reference answer and evidence pages.

Retrieval and generation are measured **separately**, every retrieval technique is tested in an ablation, and techniques that did not help were rejected.

## Results

### Retrieval (all 150 questions)

A hit means a correct evidence page is in the top-k results.

| Method | Recall@5 | Recall@10 | MRR@20 |
|---|---|---|---|
| Dense (bge-base), all filings (baseline) | 0.393 | 0.493 | 0.265 |
| **Dense, filtered to the selected filing (final)** | **0.593** | **0.700** | **0.447** |
| BM25, filtered | 0.213 | 0.253 | 0.155 |
| Hybrid (RRF of dense + BM25), filtered | 0.260 | 0.360 | 0.217 |
| Hybrid + cross-encoder re-rank, filtered | 0.360 | 0.460 | 0.265 |
| Dense + cross-encoder re-rank, filtered | 0.527 | 0.713 | 0.369 |

### Answers (fixed random 50 questions)

Generator `openai/gpt-oss-20b`, judge `openai/gpt-oss-120b` (both via Groq). The judge allows rounding differences up to about 1%.

| Version | Correct | Wrong | "Not found" | All evidence retrieved |
|---|---|---|---|---|
| Baseline: all filings, top 5 | 30% | 20% | 50% | 34% |
| **Final: filtered, top 5** | **38%** | **18%** | 44% | 52% |
| Filtered, top 10 | 38% | 22% | 40% | 70% |

- Baseline → final: 4 answers fixed, 0 broken (McNemar exact p = 0.125; positive direction, not significant at n = 50).
- Top 5 → top 10: 4 fixed, 4 broken (p = 1.0). More context reduced refusals but added wrong answers.

## Key findings

1. **The filing filter is the largest gain** (Recall@5 0.39 → 0.59). Most baseline misses were the right topic in the wrong company or year: every 10-K discusses "capital expenditures" and "net income".
2. **Hybrid search and re-ranking hurt here.** Questions use analyst language ("capital expenditure"), while filings use accounting language ("purchases of property, plant and equipment"), so BM25 matched poorly (Recall@5 0.21) and dragged hybrid down. The general-purpose re-ranker preferred narrative text over the tables that hold the numbers (0.59 → 0.53).
3. **"At least one evidence page found" overstates retrieval.** Calculation questions need several pages; only 45% of questions had all their evidence in the top 5 (60% in the top 10).
4. **Retrieval is no longer the bottleneck.** In the final version, when evidence was missing the model mostly answered "Not found" rather than guessing. Remaining errors come from reading flattened PDF tables and multi-step calculations (for example, reading a store count backwards).

## Pipeline

1. **Ingestion:** download the 84 FinanceBench filings (PDF).
2. **Parsing:** PyMuPDF, page by page; evidence page numbers verified to be 0-based (173 of 189 evidence snippets found at offset 0).
3. **Chunking:** 1,200 characters with 200 overlap → 44,147 chunks, each keeping filing and page.
4. **Embedding:** `BAAI/bge-base-en-v1.5` with its query instruction; cosine similarity in NumPy.
5. **Retrieval:** dense search within the selected filing (BM25, RRF and `BAAI/bge-reranker-base` evaluated and rejected).
6. **Generation:** answer only from the retrieved context, cite pages, reply "Not found in the provided context." when the answer is missing.
7. **Evaluation:** Recall@k, MRR and full-evidence recall for retrieval; LLM-as-judge (CORRECT / INCORRECT / NOT_FOUND) and McNemar tests for answers.

## App

`app.py` is a Streamlit app: choose a filing, pick a FinanceBench example or type a question, and get an answer with page citations, the reference answer (for examples) and the five source chunks.

## How to run

The notebook runs in Google Colab (T4 GPU recommended for embedding). It saves PDFs, pages, chunks, embeddings, answers and judgments to `MyDrive/rag_project` and skips any step whose output already exists. Add a Groq API key as the Colab secret `GROQ_API_KEY`.

1. Open `notebooks/01_financial_rag.ipynb` in Colab and run all cells. The first full run embeds 44,147 chunks; answer generation is limited by the Groq free tier (about 100 requests per model per day), and the loop resumes where it stopped.
2. Start the app from the last cell, or locally:

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...
export RAG_DATA=/path/to/rag_project   # folder with chunks.parquet and chunk_emb_bge_base.npy
streamlit run app.py
```

Large data files (PDFs, parquet, embeddings) are not stored in this repository.

## Limitations

- Answer evaluation uses 50 questions because of API limits, so differences of a few answers are not statistically significant.
- The filing filter assumes the user selects the filing (as in the app); automatic routing by company and year is not evaluated.
- PDF tables become flat text, which causes most of the remaining errors.
- The judge is an LLM; answers such as "none" vs "not found" may be judged differently from a human.

## Dataset

FinanceBench (Islam et al., 2023), open-source sample of 150 questions from Patronus AI, licensed CC BY-NC 4.0, used here for non-commercial research.

## Tech stack

Python, pandas, NumPy, PyMuPDF, sentence-transformers (bge-base, bge-reranker), rank_bm25, statsmodels, Groq API (gpt-oss-20b, gpt-oss-120b), Streamlit.
