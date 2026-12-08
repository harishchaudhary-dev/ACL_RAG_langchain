"""Streamlit interface for asking questions about uploaded documents."""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass, field

import streamlit as st
from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

from prompts import (  # noqa: E402  (must load after load_dotenv)
    CHUNK_ANALYST_INSTRUCTIONS,
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
APP_NAME = "DocuMind"
CHAT_MODEL = "openai:gpt-5.5"
EMBEDDING_MODEL = "text-embedding-3-large"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
MAX_CONCURRENT_ANALYSTS = 3
SUPPORTED_TYPES = ["pdf", "txt", "md"]
SUGGESTED_QUESTIONS = [
    "Summarize the key points of these documents",
    "What are the main causes discussed?",
    "List any recommendations or solutions mentioned",
]


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KnowledgeBase:
    """An indexed set of documents plus the agent that answers questions on it."""

    agent: object
    fingerprint: str
    chunk_count: int
    files: tuple[tuple[str, int], ...] = field(default_factory=tuple)  # (name, KB)


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("kb", None)
    st.session_state.setdefault("pending_question", None)


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #0b0f0e;
    --panel: #121817;
    --panel-2: #172120;
    --line: #232f2c;
    --text: #eef3f1;
    --muted: #8fa19b;
    --accent: #34d399;
    --accent-strong: #10b981;
    --accent-soft: rgba(52, 211, 153, .12);
    --warn: #fbbf24;
    --radius: 14px;
}

html, body, .stApp, [data-testid="stMarkdownContainer"] {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 920px; padding: 1.5rem 1.5rem 7rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--panel);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
.brand { display: flex; align-items: center; gap: .65rem; margin-bottom: 1.4rem; }
.brand-logo {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
    background: linear-gradient(135deg, var(--accent), var(--accent-strong));
    color: #04130d; font-weight: 700; font-size: 1.05rem;
}
.brand-name { font-weight: 700; font-size: 1.1rem; letter-spacing: -.02em; }
.section-label {
    margin: 1.4rem 0 .55rem; color: var(--muted);
    font-size: .7rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
}

/* ---------- Top bar ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.6rem; }
.topbar h1 { margin: 0; font-size: 1.35rem; font-weight: 650; letter-spacing: -.02em; }
.pill {
    display: inline-flex; align-items: center; gap: .4rem; padding: .3rem .75rem;
    border: 1px solid var(--line); border-radius: 999px;
    background: var(--panel); color: var(--muted); font-size: .78rem; font-weight: 500;
}
.pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
.pill.ready { color: var(--accent); border-color: rgba(52, 211, 153, .35); background: var(--accent-soft); }
.pill.ready::before { background: var(--accent); box-shadow: 0 0 8px var(--accent); }

/* ---------- Empty state ---------- */
.hero { text-align: center; padding: 2.5rem 0 1.8rem; }
.hero h2 { margin: 0 0 .6rem; font-size: 2.15rem; font-weight: 700; letter-spacing: -.035em; }
.hero h2 span { color: var(--accent); }
.hero p { max-width: 520px; margin: 0 auto; color: var(--muted); line-height: 1.6; }
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: .9rem; margin-top: 1.8rem; }
.step {
    padding: 1.1rem 1.2rem; border: 1px solid var(--line);
    border-radius: var(--radius); background: var(--panel);
}
.step-num {
    display: inline-grid; place-items: center; width: 26px; height: 26px; margin-bottom: .7rem;
    border-radius: 8px; background: var(--accent-soft); color: var(--accent);
    font-size: .8rem; font-weight: 700;
}
.step b { display: block; margin-bottom: .2rem; font-size: .95rem; }
.step span { color: var(--muted); font-size: .84rem; line-height: 1.5; }
@media (max-width: 720px) { .steps { grid-template-columns: 1fr; } }

/* ---------- Document list ---------- */
.doc {
    display: flex; align-items: center; justify-content: space-between; gap: .6rem;
    padding: .6rem .75rem; margin-bottom: .4rem;
    border: 1px solid var(--line); border-radius: 10px; background: var(--panel-2);
}
.doc-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: .84rem; }
.doc-size { flex-shrink: 0; color: var(--muted); font-size: .74rem; }
.stat-row { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin-top: .6rem; }
.stat { padding: .6rem .75rem; border: 1px solid var(--line); border-radius: 10px; background: var(--panel-2); }
.stat b { display: block; font-size: 1.15rem; letter-spacing: -.02em; }
.stat span { color: var(--muted); font-size: .72rem; }

/* ---------- Widgets ---------- */
[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #2f4540; border-radius: var(--radius); background: var(--panel-2);
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); }
.stButton > button {
    border-radius: 10px; font-weight: 600; transition: all .15s ease;
    border: 1px solid var(--line); background: var(--panel-2); color: var(--text);
}
.stButton > button:hover { border-color: var(--accent); color: var(--accent); }
.stButton > button[kind="primary"] {
    border: none; color: #04130d;
    background: linear-gradient(135deg, var(--accent), var(--accent-strong));
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.08); color: #04130d; }
.stButton > button:disabled { opacity: .45; }

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
    padding: .9rem 1rem; margin-bottom: .6rem; background: transparent;
    border: 1px solid transparent; border-radius: var(--radius);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: var(--panel); border-color: var(--line);
}
[data-testid="stChatInput"] {
    border: 1px solid var(--line); border-radius: 16px; background: var(--panel);
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft);
}
.suggest-label { margin: .4rem 0 .6rem; color: var(--muted); font-size: .8rem; }
a { color: var(--accent) !important; }
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Document processing & agent construction
# --------------------------------------------------------------------------- #
def uploaded_file_to_document(uploaded_file) -> Document:
    """Extract text from a supported Streamlit UploadedFile."""
    raw_data = uploaded_file.getvalue()
    suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if suffix == "pdf":
        reader = PdfReader(io.BytesIO(raw_data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = raw_data.decode("utf-8", errors="replace")

    if not text.strip():
        raise ValueError(f"No readable text was found in {uploaded_file.name}.")

    return Document(page_content=text, metadata={"source": uploaded_file.name})


def file_set_id(uploaded_files) -> str:
    """Return a stable identifier for the currently uploaded file contents."""
    digest = hashlib.sha256()
    for uploaded_file in uploaded_files:
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


def build_agent(documents: list[Document]):
    """Build a session-local vector index and Deep Agent."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = InMemoryVectorStore(embeddings)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    vector_store.add_documents(chunks)

    backend = StateBackend()

    @tool(parse_docstring=True)
    def search_documentation(query: str) -> str:
        """Search uploaded documents and save matching chunks to the agent filesystem.

        Args:
            query: Natural-language search query.

        Returns:
            File paths where retrieved chunks were saved under /retrieved/.
        """
        retrieved_docs = vector_store.similarity_search(
            query, k=min(TOP_K, len(chunks))
        )
        batch_id = uuid.uuid4().hex[:8]
        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"
            content = (
                f"# Source: {doc.metadata.get('source', 'unknown')}\n\n"
                f"{doc.page_content}"
            )
            uploads.append((path, content.encode("utf-8")))
            saved_paths.append(path)

        backend.upload_files(uploads)
        return f"Saved {len(saved_paths)} document chunks:\n" + "\n".join(saved_paths)

    instructions = (
        RAG_WORKFLOW_INSTRUCTIONS
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
            max_concurrent_analysts=MAX_CONCURRENT_ANALYSTS
        )
    )
    analyst = {
        "name": "chunk-analyst",
        "description": "Analyze one retrieved document chunk for the user's question.",
        "system_prompt": CHUNK_ANALYST_INSTRUCTIONS,
    }
    agent = create_deep_agent(
        model=init_chat_model(model=CHAT_MODEL),
        tools=[search_documentation],
        backend=backend,
        system_prompt=instructions,
        subagents=[analyst],
    )
    return agent, len(chunks)


def process_documents(uploaded_files) -> KnowledgeBase:
    """Read, chunk, and index the uploads, returning a ready KnowledgeBase."""
    documents = [uploaded_file_to_document(item) for item in uploaded_files]
    agent, chunk_count = build_agent(documents)
    return KnowledgeBase(
        agent=agent,
        fingerprint=file_set_id(uploaded_files),
        chunk_count=chunk_count,
        files=tuple((f.name, max(1, len(f.getvalue()) // 1024)) for f in uploaded_files),
    )


def final_text(result: dict) -> str:
    """Extract the last readable model message from an agent result."""
    for message in reversed(result.get("messages", [])):
        text = getattr(message, "text", "")
        if text:
            return text
    return "The agent completed the request but did not return a text response."


def friendly_error(exc: Exception) -> str:
    """Translate common provider failures into actionable messages."""
    message = str(exc)
    if "insufficient_quota" in message or "no credits" in message.lower():
        return "Your OpenAI account has no credits left. Add billing credit and try again."
    if "api_key" in message.lower() or "credentials" in message.lower():
        return "OpenAI credentials are missing. Set OPENAI_API_KEY in your .env file."
    return message


# --------------------------------------------------------------------------- #
# UI components
# --------------------------------------------------------------------------- #
def render_topbar(kb: KnowledgeBase | None) -> None:
    status = (
        f'<span class="pill ready">{len(kb.files)} doc(s) ready</span>'
        if kb
        else '<span class="pill">No documents</span>'
    )
    st.markdown(
        f'<div class="topbar"><h1>Ask your documents</h1>{status}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h2>Grounded answers from <span>your files</span></h2>
            <p>{APP_NAME} indexes your documents and uses an agent that searches
            first, then answers, so every response is based on what you uploaded.</p>
        </div>
        <div class="steps">
            <div class="step"><div class="step-num">1</div><b>Upload</b>
                <span>Add PDF, TXT, or Markdown files from the sidebar.</span></div>
            <div class="step"><div class="step-num">2</div><b>Process</b>
                <span>Build a semantic index of your content in seconds.</span></div>
            <div class="step"><div class="step-num">3</div><b>Ask</b>
                <span>Chat naturally and get answers grounded in your sources.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    kb: KnowledgeBase | None = st.session_state.kb

    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="brand-logo">D</div>'
            f'<div class="brand-name">{APP_NAME}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-label">Documents</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload files",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if st.button(
            "Process documents",
            type="primary",
            disabled=not uploaded_files,
            width="stretch",
        ):
            try:
                with st.spinner("Reading, splitting, and indexing..."):
                    st.session_state.kb = process_documents(uploaded_files)
                st.session_state.messages = []
                st.toast("Documents indexed. Ask away!", icon="✅")
                st.rerun()
            except Exception as exc:  # surface any provider/parsing failure to the user
                st.error(f"Could not process the documents: {friendly_error(exc)}")

        if kb and uploaded_files and file_set_id(uploaded_files) != kb.fingerprint:
            st.warning("Selected files changed. Process them to update the index.")

        if kb:
            st.markdown('<div class="section-label">Indexed</div>', unsafe_allow_html=True)
            for name, size_kb in kb.files:
                st.markdown(
                    f'<div class="doc"><span class="doc-name" title="{name}">📄 {name}</span>'
                    f'<span class="doc-size">{size_kb} KB</span></div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="stat-row">'
                f'<div class="stat"><b>{len(kb.files)}</b><span>Files</span></div>'
                f'<div class="stat"><b>{kb.chunk_count}</b><span>Chunks</span></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-label">Session</div>', unsafe_allow_html=True)
            if st.button("Clear conversation", width="stretch"):
                st.session_state.messages = []
                st.rerun()
            if st.button("Remove all documents", width="stretch"):
                st.session_state.kb = None
                st.session_state.messages = []
                st.rerun()


def render_suggestions() -> None:
    st.markdown(
        '<div class="suggest-label">Try asking</div>', unsafe_allow_html=True
    )
    columns = st.columns(len(SUGGESTED_QUESTIONS))
    for column, question in zip(columns, SUGGESTED_QUESTIONS):
        if column.button(question, key=f"suggest-{question}", width="stretch"):
            st.session_state.pending_question = question
            st.rerun()


def answer_question(kb: KnowledgeBase, question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and analyzing your documents..."):
            try:
                result = kb.agent.invoke({"messages": [HumanMessage(content=question)]})
                answer = final_text(result)
            except Exception as exc:  # keep the chat alive on provider errors
                answer = f"I couldn't answer that question: {friendly_error(exc)}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon="📚", layout="wide")
    init_state()
    inject_theme()
    render_sidebar()

    kb: KnowledgeBase | None = st.session_state.kb
    render_topbar(kb)

    if kb is None:
        render_empty_state()
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if not st.session_state.messages:
        render_suggestions()

    typed = st.chat_input("Ask a question about your documents")
    question = st.session_state.pending_question or typed
    st.session_state.pending_question = None
    if question:
        answer_question(kb, question)


if __name__ == "__main__":
    main()
