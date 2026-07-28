"""
Cartoon Network Knowledge Assistant — a Retrieval-Augmented Generation demo.

Run with:
    streamlit run app.py

Pipeline: rag/ingest.py loads + cleans + chunks the documents, rag/embed_store.py
embeds and retrieves the most relevant chunks, rag/generate.py turns those
chunks into a grounded answer (extractive or Groq-generated).
"""

import os
import time

import streamlit as st

from rag.ingest import load_documents, build_chunk_records, load_uploaded_document
from rag.embed_store import VectorStore
from rag.generate import generate_answer, llm_answer_stream, MIN_CONFIDENCE

DATA_FOLDER = "data/cartoon_network_docs"

EXAMPLE_QUESTIONS = [
    "Who created Ben 10?",
    "What network does Adventure Time air on?",
    "What is We Bare Bears about?",
    "When did Steven Universe premiere?",
]

st.set_page_config(page_title="Cartoon Network Knowledge Assistant", page_icon="📺", layout="wide")


@st.cache_resource(show_spinner="Loading and indexing documents...")
def load_store():
    docs = load_documents(DATA_FOLDER)
    chunks = build_chunk_records(docs)
    store = VectorStore()
    store.build(chunks)
    return store, docs, chunks


store, docs, chunks = load_store()

if "uploaded_names" not in st.session_state:
    st.session_state["uploaded_names"] = set()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=10, value=3)
    mode = st.radio("Answer mode", ["extractive", "llm"], index=0,
                     help="Extractive works with no setup. LLM mode needs GROQ_API_KEY set.")
    min_confidence = st.slider(
        "Minimum similarity confidence", min_value=0.0, max_value=1.0,
        value=MIN_CONFIDENCE, step=0.05,
        help="Below this cosine-similarity score, the assistant refuses to "
             "answer instead of guessing from a weak match.",
    )

    st.divider()
    st.header("Upload documents")
    uploaded_files = st.file_uploader(
        "Add .txt documents to the index",
        type=["txt"],
        accept_multiple_files=True,
        help="Adds new documents to this running session's index. Not saved to disk — restart the app to reset.",
    )

    if uploaded_files:
        new_files = [f for f in uploaded_files if f.name not in st.session_state["uploaded_names"]]
        if new_files:
            new_docs = [load_uploaded_document(f.name, f.getvalue()) for f in new_files]
            new_docs = [d for d in new_docs if d["text"].strip()]
            if new_docs:
                new_chunks = build_chunk_records(new_docs)
                store.add_chunks(new_chunks)
                docs.extend(new_docs)
                chunks.extend(new_chunks)
                st.success(f"Indexed {len(new_docs)} uploaded document(s) → {len(new_chunks)} new chunks")
            skipped = len(new_files) - len(new_docs)
            if skipped:
                st.warning(f"Skipped {skipped} empty file(s).")
            st.session_state["uploaded_names"].update(f.name for f in new_files)

    st.divider()
    st.caption(f"Indexed **{len(docs)}** documents → **{len(chunks)}** chunks")

    with st.expander("Index stats"):
        index_stats = store.stats()
        st.write(f"- Embedding model: `{index_stats['model_name']}`")
        st.write(f"- Embedding dimension: {index_stats['embedding_dim']}")
        st.write(f"- Indexed chunks: {index_stats['num_chunks']}")

    with st.expander("Documents in this index"):
        for d in docs:
            st.write(f"- {d['title']}")

st.title("📺 Cartoon Network Knowledge Assistant")
st.caption("Ask anything about Cartoon Network shows and characters.")

if "query" not in st.session_state:
    st.session_state["query"] = ""
if "run_search" not in st.session_state:
    st.session_state["run_search"] = False

st.caption("Try an example:")
example_cols = st.columns(len(EXAMPLE_QUESTIONS))
for col, question in zip(example_cols, EXAMPLE_QUESTIONS):
    if col.button(question, use_container_width=True):
        st.session_state["query"] = question
        st.session_state["run_search"] = True

query = st.text_input("Your question", key="query", placeholder="e.g. Who created Ben 10?")
search_clicked = st.button("Search", type="primary")

run_search = search_clicked or st.session_state["run_search"]
st.session_state["run_search"] = False  # one-shot trigger from an example button

if run_search and query.strip():
    retrieval_start = time.perf_counter()
    with st.spinner("Retrieving relevant chunks..."):
        retrieved = store.query(query, top_k=top_k)
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

    st.subheader("Answer")

    can_stream = (
        mode == "llm"
        and retrieved
        and retrieved[0][1] >= min_confidence
        and bool(os.environ.get("GROQ_API_KEY"))
    )

    generation_start = time.perf_counter()
    if can_stream:
        answer = st.write_stream(llm_answer_stream(query, retrieved))
    else:
        with st.spinner("Generating answer..."):
            answer = generate_answer(query, retrieved, mode=mode, min_confidence=min_confidence)
        st.markdown(answer)
    generation_ms = (time.perf_counter() - generation_start) * 1000

    with st.expander("⏱️ Query diagnostics"):
        top_score = retrieved[0][1] if retrieved else 0.0
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Chunks retrieved", len(retrieved))
        d2.metric("Top similarity", f"{top_score:.2f}")
        d3.metric("Retrieval time", f"{retrieval_ms:.0f} ms")
        d4.metric("Generation time", f"{generation_ms:.0f} ms")

    st.subheader("Sources")
    for chunk, score in retrieved:
        confidence_icon = "🟢" if score >= min_confidence else "🔴"
        with st.expander(f"{confidence_icon} {chunk.doc_title}  ·  similarity {score:.2f}"):
            st.write(chunk.text)
elif run_search:
    st.warning("Type a question first.")
