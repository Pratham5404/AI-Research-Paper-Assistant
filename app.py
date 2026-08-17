"""
Streamlit front-end for the Research Paper Assistant.

Three tabs:
  1. Upload & Process   - drop in PDFs, build the vector index
  2. Chat                - ask questions across all uploaded papers, with citations
  3. Summaries           - get a structured summary of any individual paper

Kept the UI logic here and pushed everything else into src/, so this file
is really just wiring things together and rendering.
"""

import os
import uuid
import streamlit as st

import config
from src.document_processor import process_uploaded_files
from src.vector_store import build_vector_store, get_retriever
from src.rag_engine import build_qa_chain, ask_question
from src.summarizer import summarize_paper, filter_chunks_by_source


st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon="📄",
    layout="wide",
)

# --- dark theme + custom typography so this doesn't look like a stock Streamlit demo ---
# Fonts: "Sora" for headings (geometric, modern, a bit editorial) and
# "Plus Jakarta Sans" for body text (warm, humanist, very readable at small sizes).
# Both are free Google Fonts and read as designed-by-a-person rather than default UI font.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ---- base palette ---- */
    :root {
        --bg-main: #10121a;
        --bg-panel: #171a26;
        --bg-card: #1d2133;
        --border-soft: #2a2f45;
        --accent: #8b7fff;
        --accent-soft: #4f4a8a;
        --text-main: #e8e8f0;
        --text-dim: #9a9cb8;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: var(--bg-main);
        color: var(--text-main);
    }

    h1, h2, h3 {
        font-family: 'Sora', sans-serif;
        font-weight: 600;
        color: #f4f3ff;
        letter-spacing: -0.01em;
    }

    /* subtitle / caption under the title */
    .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--text-dim) !important;
    }

    /* tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid var(--border-soft);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: var(--text-dim);
        font-family: 'Sora', sans-serif;
        font-weight: 500;
        font-size: 0.9rem;
        padding: 10px 4px;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
    }

    /* buttons */
    .stButton > button {
        background: linear-gradient(135deg, #8b7fff, #6a5fd6);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Sora', sans-serif;
        font-weight: 500;
        padding: 0.55rem 1.1rem;
        transition: transform 0.1s ease, box-shadow 0.2s ease;
    }
    .stButton > button:hover {
        box-shadow: 0 4px 18px rgba(139, 127, 255, 0.35);
        transform: translateY(-1px);
    }

    /* file uploader + inputs */
    [data-testid="stFileUploaderDropzone"], .stSelectbox > div > div, .stChatInput {
        background-color: var(--bg-panel) !important;
        border: 1px solid var(--border-soft) !important;
        border-radius: 10px !important;
    }

    /* chat bubbles */
    [data-testid="stChatMessage"] {
        background-color: var(--bg-panel);
        border: 1px solid var(--border-soft);
        border-radius: 12px;
        padding: 4px 6px;
    }

    /* citation / source cards */
    .source-card {
        background-color: var(--bg-card);
        border-left: 3px solid var(--accent);
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 0.86rem;
        color: var(--text-main);
        font-family: 'JetBrains Mono', monospace;
        line-height: 1.5;
    }
    .source-card b {
        font-family: 'Sora', sans-serif;
        color: var(--accent);
    }

    /* uploaded paper pills */
    .paper-pill {
        display: inline-block;
        background-color: rgba(139, 127, 255, 0.12);
        color: #c3bcff;
        border: 1px solid var(--accent-soft);
        padding: 4px 12px;
        border-radius: 14px;
        font-size: 0.78rem;
        font-family: 'Sora', sans-serif;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    /* expander (source list) */
    .streamlit-expanderHeader {
        font-family: 'Sora', sans-serif;
        color: var(--text-dim) !important;
    }

    /* alerts */
    .stAlert {
        background-color: var(--bg-panel);
        border: 1px solid var(--border-soft);
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- session state defaults ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "paper_names" not in st.session_state:
    st.session_state.paper_names = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


st.title("📄 Research Paper Assistant")
st.caption("Upload research papers and ask questions, get summaries, and trace every answer back to its source.")

if not config.GROQ_API_KEY:
    st.warning(
        "No GROQ_API_KEY found. Add one to your `.env` file before asking "
        "questions or generating summaries (uploading/embedding still works without it). "
        "Get a free key at console.groq.com/keys"
    )

tab_upload, tab_chat, tab_summary = st.tabs(["📥 Upload & Process", "💬 Chat", "📝 Summaries"])


# ---------------------------------------------------------------- UPLOAD TAB
with tab_upload:
    st.subheader("Upload your papers")
    uploaded_files = st.file_uploader(
        "Drop one or more PDF research papers here",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Papers", type="primary"):
        with st.spinner("Reading PDFs, chunking text, and building the vector index... this can take a minute for large papers."):
            saved_paths = []
            for f in uploaded_files:
                path = os.path.join(config.DATA_DIR, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                saved_paths.append(path)

            chunks, names = process_uploaded_files(saved_paths)
            store = build_vector_store(chunks)
            chain = build_qa_chain(store)

            st.session_state.chunks = chunks
            st.session_state.paper_names = names
            st.session_state.vector_store = store
            st.session_state.qa_chain = chain
            st.session_state.chat_history = []

        st.success(f"Processed {len(names)} paper(s) into {len(chunks)} searchable chunks.")

    if st.session_state.paper_names:
        st.write("**Currently loaded papers:**")
        for name in st.session_state.paper_names:
            st.markdown(f'<span class="paper-pill">{name}</span>', unsafe_allow_html=True)


# ------------------------------------------------------------------ CHAT TAB
with tab_chat:
    if not st.session_state.qa_chain:
        st.info("Upload and process at least one paper first (see the Upload tab).")
    else:
        for turn in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                st.write(turn["answer"])
                if turn["sources"]:
                    with st.expander(f"View {len(turn['sources'])} source(s)"):
                        for s in turn["sources"]:
                            st.markdown(
                                f'<div class="source-card"><b>{s["paper"]}</b> - page {s["page"]}<br>{s["snippet"]}</div>',
                                unsafe_allow_html=True,
                            )

        question = st.chat_input("Ask something about your papers...")
        if question:
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching papers and drafting an answer..."):
                    result = ask_question(st.session_state.qa_chain, question)
                st.write(result["answer"])
                if result["sources"]:
                    with st.expander(f"View {len(result['sources'])} source(s)"):
                        for s in result["sources"]:
                            st.markdown(
                                f'<div class="source-card"><b>{s["paper"]}</b> - page {s["page"]}<br>{s["snippet"]}</div>',
                                unsafe_allow_html=True,
                            )

            st.session_state.chat_history.append(
                {"question": question, "answer": result["answer"], "sources": result["sources"]}
            )


# -------------------------------------------------------------- SUMMARY TAB
with tab_summary:
    if not st.session_state.chunks:
        st.info("Upload and process at least one paper first (see the Upload tab).")
    else:
        chosen_paper = st.selectbox("Choose a paper to summarize", st.session_state.paper_names)
        if st.button("Generate Summary"):
            with st.spinner(f"Summarizing '{chosen_paper}'..."):
                paper_chunks = filter_chunks_by_source(st.session_state.chunks, chosen_paper)
                summary = summarize_paper(paper_chunks)
            st.markdown(summary)
