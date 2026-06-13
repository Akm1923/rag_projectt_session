"""Streamlit entry point for the RAG document chatbot.

Run with:
    streamlit run app.py

The PDF is parsed, chunked, and embedded exactly once per upload. The
resulting FAISS index and LCEL retrieval chain are stashed in
`st.session_state` so reruns triggered by chat input are cheap.
"""

from __future__ import annotations

import os
import tempfile

import streamlit as st

from src.config import validate_env
from src.document_processor import load_and_split_pdf
from src.llm_pipeline import create_rag_chain, generate_response
from src.vector_store import create_vector_store

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
try:
    validate_env()
except EnvironmentError as exc:
    st.error(str(exc))
    st.stop()

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Document Chatbot")
st.caption(
    "Upload a PDF, ask questions, and the assistant will answer strictly "
    "from the document — or reply with **Not found in document**."
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
# `processed_filename` is the key that prevents reprocessing the same file
# on every Streamlit rerun (which happens on every widget interaction).
DEFAULTS = {
    "vectors": None,                # FAISS vector store
    "chain": None,                  # Compiled LCEL retrieval chain
    "messages": [],                 # Chat history
    "processed_filename": None,     # Name of the currently indexed PDF
    "chunk_count": 0,               # Number of chunks in the current index
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Sidebar — upload + processing
# ---------------------------------------------------------------------------
def _process_upload(uploaded_file) -> None:
    """Save the upload to a temp file, embed it, and build the RAG chain."""
    suffix = os.path.splitext(uploaded_file.name)[1] or ".pdf"
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(tmp_fd, "wb") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())

        with st.spinner("Reading and chunking the PDF…"):
            chunks = load_and_split_pdf(tmp_path)

        with st.spinner("Embedding chunks into FAISS (one-time per session)…"):
            st.session_state.vectors = create_vector_store(chunks)

        with st.spinner("Wiring up the LLM chain…"):
            st.session_state.chain = create_rag_chain(st.session_state.vectors)

        st.session_state.processed_filename = uploaded_file.name
        st.session_state.chunk_count = len(chunks)
        st.session_state.messages = []  # Reset chat for the new document
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        is_new_file = uploaded_file.name != st.session_state.processed_filename
        if is_new_file:
            try:
                _process_upload(uploaded_file)
            except Exception as exc:  # noqa: BLE001 - surface any failure
                st.error(f"Failed to process PDF: {exc}")
                st.session_state.vectors = None
                st.session_state.chain = None
                st.session_state.processed_filename = None

    st.divider()
    st.header("2. Status")
    if st.session_state.processed_filename:
        st.success(f"Indexed: **{st.session_state.processed_filename}**")
        st.write(f"Chunks: {st.session_state.chunk_count}")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    else:
        st.info("Upload a PDF to begin.")

# ---------------------------------------------------------------------------
# Main panel — chat
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about the document…"):
    if st.session_state.chain is None:
        st.warning("Please upload a PDF in the sidebar first.")
        st.stop()

    # Echo the user message immediately.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and stream the assistant reply.
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                response = generate_response(st.session_state.chain, prompt)
            except Exception as exc:  # noqa: BLE001
                response = (
                    "Not found in document "
                    f"(the model call failed: {exc})"
                )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
