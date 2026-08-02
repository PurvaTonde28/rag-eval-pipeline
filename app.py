import os
import html as html_lib
import uuid
import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

STRATEGIES = {
    "fixed_size_chunking": "Fixed-size",
    "large_chunking": "Large chunks",
    "semantic_chunking": "Semantic",
}

st.set_page_config(page_title="NeuralDocs", page_icon="📎", layout="wide")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --ink: #1C2B3A;
  --ink-dim: #5B6B6A;
  --paper-dim: #E8ECEB;
  --moss: #2F6E62;
  --amber: #C98A3B;
  --hairline: #D6DAD8;
}

html, body, [class*="css"], p, div, span, li {
  font-family: 'IBM Plex Sans', sans-serif;
}

.masthead {
  border-bottom: 1px solid var(--hairline);
  padding-bottom: 16px;
  margin-bottom: 24px;
}
.masthead .eyebrow {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--moss);
  margin-bottom: 6px;
}
.masthead h1 {
  font-family: 'Fraunces', serif;
  font-weight: 600;
  font-size: 2.3rem;
  margin: 0;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.masthead p {
  color: var(--ink-dim);
  margin-top: 8px;
  font-size: 0.95rem;
}

section[data-testid="stSidebar"] {
  background-color: var(--paper-dim);
  border-right: 1px solid var(--hairline);
}
section[data-testid="stSidebar"] h3 {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--moss);
}

.stButton>button {
  border-radius: 4px;
  border: 1px solid var(--moss);
  color: var(--moss);
  font-weight: 500;
}
.stButton>button:hover {
  background-color: var(--moss);
  color: white;
  border: 1px solid var(--moss);
}

[data-testid="stChatMessage"] {
  border-radius: 10px;
  border: 1px solid var(--hairline);
}

.citation-card {
  border-left: 3px solid var(--amber);
  background: var(--paper-dim);
  padding: 8px 14px;
  margin-bottom: 8px;
  border-radius: 0 4px 4px 0;
}
.citation-card .tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  color: var(--moss);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.citation-card .snippet {
  font-size: 0.85rem;
  color: var(--ink);
  margin-top: 4px;
  opacity: 0.82;
  line-height: 1.4;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# --- Per-visitor session ID. Fresh on every real page load (Streamlit
# starts a new session on reload), so a new visitor never sees a previous
# visitor's document or chat -- and it's what every API call is scoped by,
# so concurrent visitors never share state either. ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
SID = st.session_state.session_id

if "messages" not in st.session_state:
    try:
        resp = requests.get(f"{API_URL}/history", params={"session_id": SID}, timeout=10)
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


def render_sources(sources):
    """Signature UI element: citation cards, styled like a highlighted
    passage with a margin tab -- reinforces that every answer traces back
    to an exact page, not just a generic 'sources' dump."""
    if not sources:
        return
    with st.expander(f"📎 Evidence ({len(sources)} passages)"):
        for s in sources:
            page = html_lib.escape(str(s.get("page", "?")))
            strategy = html_lib.escape(str(s.get("chunk_strategy", "?")))
            snippet = html_lib.escape(s.get("text", ""))
            st.markdown(
                f"""<div class="citation-card">
                    <div class="tag">Page {page} &middot; {strategy}</div>
                    <div class="snippet">{snippet}</div>
                </div>""",
                unsafe_allow_html=True,
            )


with st.sidebar:
    st.markdown("### Build knowledge base")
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
                    resp = requests.post(
                        f"{API_URL}/documents",
                        data={"session_id": SID},
                        files=files_payload,
                        timeout=300,
                    )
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
        st.success(f"Indexed → {counts_str}")
    else:
        st.info("👆 Upload a PDF and click 'Process document(s)' to start chatting.")

    st.markdown("---")
    st.markdown("### Settings")
    strategy_choice = st.selectbox(
        "Chunking strategy to query",
        options=list(STRATEGIES.keys()),
        format_func=lambda k: STRATEGIES[k],
        help="Switching strategies for the first time in a session takes a few extra seconds to build.",
    )
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=3)

    if st.button("🗑️ Clear chat", use_container_width=True):
        try:
            requests.delete(f"{API_URL}/history", params={"session_id": SID}, timeout=10)
        except requests.RequestException:
            pass
        st.session_state.messages = []
        st.rerun()

st.markdown(
    """<div class="masthead">
        <div class="eyebrow">Document Intelligence &middot; Grounded Q&amp;A</div>
        <h1>NeuralDocs</h1>
        <p>Ask your PDF anything. Every answer traces back to the exact page it came from.</p>
    </div>""",
    unsafe_allow_html=True,
)

if not st.session_state.indexed:
    st.info("👈 Upload and process a document to begin.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant":
                render_sources(msg.get("sources"))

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
                        json={
                            "session_id": SID,
                            "question": question,
                            "collection_name": strategy_choice,
                            "k": k,
                        },
                        timeout=60,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    answer, sources = result["answer"], result["sources"]
                except requests.RequestException as e:
                    answer, sources = f"Something went wrong: {e}", []

                st.write(answer)
                render_sources(sources)

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})