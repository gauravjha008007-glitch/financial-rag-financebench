"""Financial Research Assistant: RAG over SEC filings (FinanceBench) with page citations."""
import os
import time

import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

DATA = os.environ.get("RAG_DATA", "data")
GEN_MODEL = "openai/gpt-oss-20b"
TOP_K = 5
QP = "Represent this sentence for searching relevant passages: "
SYSTEM = ("You are a financial analyst. Answer the question using ONLY the context from SEC filings. "
          "If the context does not contain the answer, reply exactly: Not found in the provided context. "
          "Show any calculation briefly, give the final answer clearly, and cite pages like (p. 45).")

st.set_page_config(page_title="Financial Research Assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_model():
    return SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")


@st.cache_resource(show_spinner="Loading the filings index...")
def load_index():
    chunks = pd.read_parquet(f"{DATA}/chunks.parquet")
    emb_path = f"{DATA}/chunk_emb_bge_base.npy"
    emb = np.load(emb_path, mmap_mode="r") if os.path.exists(emb_path) else None
    return chunks, emb


@st.cache_resource
def load_examples():
    from datasets import load_dataset
    return load_dataset("PatronusAI/financebench", split="train").to_pandas()[["doc_name", "question", "answer"]]


@st.cache_data(show_spinner="Embedding this filing (first time only)...")
def filing_embeddings(doc):
    chunks, emb = load_index()
    idx = np.where(chunks["doc_name"].values == doc)[0]
    if emb is not None:
        return idx, np.asarray(emb[idx])
    texts = chunks["text"].values[idx].tolist()
    return idx, load_model().encode(texts, batch_size=64, normalize_embeddings=True)


def retrieve(doc, question, k=TOP_K):
    idx, E = filing_embeddings(doc)
    q = load_model().encode(QP + question, normalize_embeddings=True)
    s = E @ q
    order = np.argsort(-s)[:k]
    return idx[order], s[order]


def answer(doc, question):
    chunks, _ = load_index()
    hits, sims = retrieve(doc, question)
    context = "\n\n---\n\n".join(
        f"[{doc}, page {int(chunks['page'].iat[i]) + 1}]\n{chunks['text'].iat[i]}" for i in hits)
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    t0 = time.time()
    r = client.chat.completions.create(
        model=GEN_MODEL, temperature=0, max_tokens=800, reasoning_effort="low",
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    return r.choices[0].message.content or "", hits, sims, time.time() - t0


st.title("📊 Financial Research Assistant")
st.caption("Ask questions about a company's SEC filing. Answers use only the retrieved pages and cite them. "
           "Retrieval: bge-base embeddings within the selected filing · Generation: gpt-oss-20b via Groq")

chunks, _ = load_index()
examples = load_examples()

with st.sidebar:
    st.header("1. Choose a filing")
    doc = st.selectbox("Filing", sorted(chunks["doc_name"].unique()))
    doc_q = examples[examples["doc_name"] == doc]
    st.header("2. Pick an example (optional)")
    choice = st.selectbox("FinanceBench questions for this filing",
                          ["Type my own question"] + doc_q["question"].tolist())

default_q = "" if choice == "Type my own question" else choice
question = st.text_area("Your question", value=default_q, height=100)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching the filing and writing the answer..."):
        text, hits, sims, secs = answer(doc, question.strip())

    st.subheader("Answer")
    st.markdown(text.replace("\\[", "$$").replace("\\]", "$$").replace("\\(", "$").replace("\\)", "$"))
    st.caption(f"Generated in {secs:.1f}s from the top {TOP_K} chunks of {doc}")

    gold = doc_q[doc_q["question"] == question.strip()]
    if len(gold):
        st.info(f"**FinanceBench reference answer:** {gold['answer'].iat[0]}")

    st.subheader("Sources")
    for rank, (i, s) in enumerate(zip(hits, sims), start=1):
        page = int(chunks["page"].iat[i]) + 1
        with st.expander(f"{rank}. Page {page}  ·  similarity {s:.2f}"):
            st.text(chunks["text"].iat[i])