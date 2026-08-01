import os
import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

STRATEGIES = {
    "fixed_size_chunking": "Fixed-size",
    "large_chunking": "Large chunks",
    "semantic_chunking": "Semantic",
}

st.set_page_config(page_title="RAG Chat", page_icon="📄", layout="wide")

# --- Load persisted state on first run (survives a page refresh) ---
if "messages" not in st.session_state:
    try:
        resp = requests.get(f"{API_URL}/history", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.messages = data["messages"]
        st.session_state.chunk_counts = (
            data["documents"][0]["chunk_counts"] if data["documents"] else {}
        )
        st.session_state.indexed = bool(data["documents"])
    except requests.RequestException:
        st.session_state.messages = []
        st.session_state.chunk_counts = {}
        st.session_state.indexed = False

with st.sidebar:
    st.markdown("### 1. Build knowledge base")
    uploaded_files = st.file_uploader(
        "Upload PDF document(s)", type=["pdf"], accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("⚙️ Process document(s)", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one PDF first.")
        else:
            with st.spinner("Indexing via API..."):
                files_payload = [
                    ("files", (f.name, f.getvalue(), "application/pdf"))
                    for f in uploaded_files
                ]
                try:
                    resp = requests.post(f"{API_URL}/documents", files=files_payload, timeout=300)
                    resp.raise_for_status()
                    result = resp.json()
                    st.session_state.indexed = True
                    st.session_state.chunk_counts = result["chunk_counts"]
                    st.session_state.messages = []
                except requests.RequestException as e:
                    st.error(f"Indexing failed: {e}")

    if st.session_state.indexed:
        counts_str = " / ".join(
            f"{STRATEGIES.get(k, k)}: {v}" for k, v in st.session_state.chunk_counts.items()
        )
        st.success(f"Indexed → chunks per strategy: {counts_str}")
    else:
        st.info("👆 Upload a PDF and click 'Process document(s)' to start chatting.")

    st.markdown("---")
    st.markdown("### 2. Settings")
    strategy_choice = st.selectbox(
        "Chunking strategy to query",
        options=list(STRATEGIES.keys()),
        format_func=lambda k: STRATEGIES[k],
        help="Switching strategies for the first time in a session takes a few extra seconds to build.",
    )
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=3)

    if st.button("🗑️ Clear chat", use_container_width=True):
        try:
            requests.delete(f"{API_URL}/history", timeout=10)
        except requests.RequestException:
            pass
        st.session_state.messages = []
        st.rerun()

st.title("📄 RAG Chat")
st.caption("Streamlit UI → FastAPI service → RAG pipeline")

if not st.session_state.indexed:
    st.info("👈 Upload and process a document first.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📚 Sources retrieved"):
                    for i, s in enumerate(msg["sources"], 1):
                        st.markdown(f"**{i}. Page {s['page']}** · strategy: `{s['chunk_strategy']}`")
                        st.caption(s["text"])

    question = st.chat_input("Ask something about your document...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question, "sources": []})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving + generating..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/query",
                        json={"question": question, "collection_name": strategy_choice, "k": k},
                        timeout=60,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    answer, sources = result["answer"], result["sources"]
                except requests.RequestException as e:
                    answer, sources = f"Something went wrong: {e}", []

                st.write(answer)
                if sources:
                    with st.expander("📚 Sources retrieved"):
                        for i, s in enumerate(sources, 1):
                            st.markdown(f"**{i}. Page {s['page']}** · strategy: `{s['chunk_strategy']}`")
                            st.caption(s["text"])

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})