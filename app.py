import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from pdf_loader import load_pdfs
from cleaner import clean_documents
from chunkers.fixed_size_chunking import fixed_chunking
from chunkers.large_chunking import large_chunks
from chunkers.semantic_chunking import semantic_chunking
from embedding import create_embeddings
from vectordb.chroma_db import store_chunks
from retriever import search
from groq import Groq

groq_client = Groq()

def generate_answer_with_sources(question, collection_name, k):
    """One retrieval call, reused for both the answer and the displayed sources —
    generator.py's generate_answer() only returns chunk text (not metadata), and its
    signature is shared with the eval scripts, so we don't touch it here."""
    results = search(question, collection_name, k)
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    context = "\n---\n".join(chunks)

    prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say so clearly.

Context:
{context}

Question: {question}"""

    completion = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
    )
    return completion.choices[0].message.content, list(zip(chunks, metadatas))

st.set_page_config(page_title="RAG Chat", page_icon="📄", layout="wide")

STRATEGIES = {
    "fixed_size_chunking": ("Fixed-size", fixed_chunking),
    "large_chunking": ("Large chunks", large_chunks),
    "semantic_chunking": ("Semantic", semantic_chunking),
}

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "chunk_counts" not in st.session_state:
    st.session_state.chunk_counts = {}

with st.sidebar:
    st.markdown("### 1. Build knowledge base")
    st.markdown("Upload PDF document(s)")
    uploaded_files = st.file_uploader(
        "Upload PDF document(s)", type=["pdf"], accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("⚙️ Process document(s)", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one PDF first.")
        else:
            os.makedirs("data", exist_ok=True)
            for f in uploaded_files:
                with open(os.path.join("data", f.name), "wb") as out:
                    out.write(f.getbuffer())

            with st.spinner("Loading and cleaning PDF(s)..."):
                docs = load_pdfs()
                docs = clean_documents(docs)

            chunk_counts = {}
            for collection_name, (label, chunk_fn) in STRATEGIES.items():
                with st.spinner(f"Chunking + embedding + storing: {label}..."):
                    chunks = chunk_fn(docs)
                    embeddings = create_embeddings(chunks)
                    store_chunks(collection_name, chunks, embeddings)
                    chunk_counts[collection_name] = len(chunks)

            st.session_state.indexed = True
            st.session_state.chunk_counts = chunk_counts
            st.session_state.messages = []

    if st.session_state.indexed:
        total_pages = None
        counts_str = " / ".join(
            f"{STRATEGIES[k][0]}: {v}" for k, v in st.session_state.chunk_counts.items()
        )
        st.success(f"Indexed → chunks per strategy: {counts_str}")
        active = ", ".join(f.name for f in uploaded_files) if uploaded_files else "(previously indexed)"
        st.caption(f"📄 Active document(s): {active}")
    else:
        st.info("👆 Upload a PDF and click 'Process document(s)' to start chatting.")

    st.markdown("---")
    st.markdown("### 2. Settings")

    strategy_choice = st.selectbox(
        "Chunking strategy to query",
        options=list(STRATEGIES.keys()),
        format_func=lambda k: STRATEGIES[k][0],
    )

    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=3)

    st.text_input("Groq model", value="openai/gpt-oss-120b", disabled=True)

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("📄 RAG Chat")
st.caption(
    "Pipeline: upload → load → clean → chunk (fixed-size / large / semantic) "
    "→ embed → store (Chroma) → retrieve → generate (Groq)"
)

if not st.session_state.indexed:
    st.info("👈 Upload and process a document first.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📚 Sources retrieved"):
                    for i, (chunk, meta) in enumerate(msg["sources"], 1):
                        page = meta.get("page", "?")
                        st.markdown(f"**{i}. Page {page}** · strategy: `{meta.get('chunk_strategy','?')}`")
                        st.caption(chunk[:300] + ("..." if len(chunk) > 300 else ""))

    question = st.chat_input("Ask something about your document...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving + generating..."):
                try:
                    answer, sources = generate_answer_with_sources(question, strategy_choice, k)
                except Exception as e:
                    answer = f"Something went wrong: {e}"
                    sources = []

                st.write(answer)
                if sources:
                    with st.expander("📚 Sources retrieved"):
                        for i, (chunk, meta) in enumerate(sources, 1):
                            page = meta.get("page", "?")
                            st.markdown(f"**{i}. Page {page}** · strategy: `{meta.get('chunk_strategy','?')}`")
                            st.caption(chunk[:300] + ("..." if len(chunk) > 300 else ""))

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})