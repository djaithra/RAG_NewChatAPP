import tempfile
from collections.abc import Sequence
from pathlib import Path

import streamlit as st
from google import genai

from rag_utils import (
    build_pipeline,
    create_vector_store,
    get_chroma_collections,
    get_vector_store,
    initialize_llm,
    is_vector_store_exists,
    load_and_chunk_document,
    load_documents_from_path,
    load_env,
)

env = load_env()

st.set_page_config(
    page_title="RAGify",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS_FILE = Path(__file__).with_name("styles.css")
st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "ingest_success_msg" not in st.session_state:
    st.session_state.ingest_success_msg = None

if "collection_name_input" not in st.session_state:
    st.session_state.collection_name_input = "default_collection"

if "uploader_reset_counter" not in st.session_state:
    st.session_state.uploader_reset_counter = 0

if "gemini_history" not in st.session_state:
    st.session_state.gemini_history = []

if "rag_response" not in st.session_state:
    st.session_state.rag_response = None

if "gemini_response" not in st.session_state:
    st.session_state.gemini_response = None

if "rag_query_input" not in st.session_state:
    st.session_state.rag_query_input = ""

if "gemini_direct_query" not in st.session_state:
    st.session_state.gemini_direct_query = ""

if "store_dir_mode" not in st.session_state:
    st.session_state.store_dir_mode = "Use Existing Store"

if "new_store_dir_name" not in st.session_state:
    st.session_state.new_store_dir_name = ""


def _get_store_dirs() -> list[str]:
    """Return sorted list of subdirectory names inside vector_data_store/."""
    base = Path("./vector_data_store")
    if base.exists() and base.is_dir():
        return sorted(d.name for d in base.iterdir() if d.is_dir())
    return []


def _clear_rag_history_and_query() -> None:
    st.session_state.chat_history = []
    st.session_state.rag_response = None
    st.session_state.rag_query_input = ""


def _clear_gemini_history_and_query() -> None:
    st.session_state.gemini_history = []
    st.session_state.gemini_response = None
    st.session_state.gemini_direct_query = ""


def _normalize_response_text(content: object) -> str:
    """Convert model output content blocks into a plain text string."""
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue

            if isinstance(item, dict):
                text_val = item.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
                continue

            text_attr = getattr(item, "text", None)
            if isinstance(text_attr, str):
                parts.append(text_attr)

        if parts:
            return "\n".join(p.strip() for p in parts if p and p.strip())

    text_attr = getattr(content, "text", None)
    if isinstance(text_attr, str):
        return text_attr

    return str(content)


st.markdown(
    """
<div class="app-page-header">
  <span class="app-page-title">🔬 RAGify</span>
  <span class="app-page-subtitle">Contextual Intelligence, Multi-document reasoning, Powered by Gemini</span>
</div>
""",
    unsafe_allow_html=True,
)

if st.session_state.ingest_success_msg:
    _msg = st.session_state.ingest_success_msg
    st.success(_msg["text"])
    if _msg.get("count"):
        st.write(f"Total documents loaded: {_msg['count']}")
    st.session_state.collection_name_input = ""
    st.session_state.uploader_reset_counter += 1
    st.session_state.ingest_success_msg = None


left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    with st.container(key="ingest_panel"):
        st.markdown("#### 🗄️ Storage Configuration")
        store_dir_mode = st.radio(
            "Vector Store Location",
            options=["Use Existing Store", "Create New Store"],
            key="store_dir_mode",
            horizontal=True,
        )
        _existing_dirs = _get_store_dirs()
        if store_dir_mode == "Use Existing Store":
            if _existing_dirs:
                _selected_dir = st.selectbox(
                    "Select Store Directory",
                    options=_existing_dirs,
                    help="ChromaDB directories found inside vector_data_store/",
                )
                persist_dir = f"./vector_data_store/{_selected_dir}"
            else:
                st.info("No existing stores found. Switch to 'Create New Store'.")
                persist_dir = "./vector_data_store/chroma_db"
        else:
            _new_dir = st.text_input(
                "New Store Directory Name",
                key="new_store_dir_name",
                placeholder="e.g. project_docs",
            ).strip()
            persist_dir = f"./vector_data_store/{_new_dir}" if _new_dir else "./vector_data_store/chroma_db"

        st.markdown("---")
        st.subheader("📂 Document Ingestion")
        st.caption("Upload PDF, TXT, or DOCX files then click Ingest.")
        _all_collections = get_chroma_collections(persist_dir)
        collection_mode = st.radio(
            "Collection Mode",
            options=["Use Existing Collection", "Create New Collection"],
            horizontal=True,
        )
        collection_name = ""
        if collection_mode == "Use Existing Collection":
            if _all_collections:
                collection_name = st.selectbox(
                    "Existing Collection",
                    options=_all_collections,
                    help="Select a collection already available in ChromaDB.",
                )
            else:
                st.info("No existing collections found. Switch to 'Create New Collection'.")
        else:
            collection_name = st.text_input(
                "New Collection Name",
                key="collection_name_input",
                placeholder="Enter a new collection name",
            ).strip()

        uploaded_files = st.file_uploader(
            "Upload documents (PDF, TXT, DOCX)",
            accept_multiple_files=True,
            key=f"upload_docs_{st.session_state.uploader_reset_counter}",
        )
        if uploaded_files:
            st.write(f"Staged {len(uploaded_files)} file(s) — click 'Ingest' to process into CHROMADB.")
        ingest = st.button("Ingest", type="primary", use_container_width=True)

with right_col:
    with st.container(key="rag_panel"):
        st.subheader("🗂️ Query the Collection")
        _available_collections = get_chroma_collections(persist_dir)
        if _available_collections:
            _default_idx = _available_collections.index(collection_name) if collection_name in _available_collections else 0
            query_collection = st.selectbox(
                "Collection to query",
                options=_available_collections,
                index=_default_idx,
                help="Lists all collections currently stored in ChromaDB.",
            )
        else:
            query_collection = ""
            st.info("No collections available to query yet. Ingest documents first.")

        user_query = st.text_input("Enter your query", key="rag_query_input")
        _rag_btn_col, _rag_clr_col = st.columns([3, 1])
        with _rag_btn_col:
            ask = st.button("Search Knowledge Base", type="primary", use_container_width=True)
        with _rag_clr_col:
            st.button(
                "Clear History",
                use_container_width=True,
                key="clear_rag",
                on_click=_clear_rag_history_and_query,
            )

        if st.session_state.rag_response:
            st.markdown(
                """
            <div class="response-banner response-banner--rag">
              <span class="response-banner__title">🗂️ Knowledge Base Response</span>
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.write(st.session_state.rag_response)

    with st.container(key="gemini_panel"):
        st.subheader("✨ Ask Gemini Directly")
        st.caption("Ask Gemini directly — no RAG, no document retrieval.")
        gemini_query = st.text_input("Enter your query", key="gemini_direct_query")
        _gem_btn_col, _gem_clr_col = st.columns([3, 1])
        with _gem_btn_col:
            ask_gemini = st.button("Ask Gemini", type="primary", use_container_width=True)
        with _gem_clr_col:
            st.button(
                "Clear History",
                use_container_width=True,
                key="clear_gemini",
                on_click=_clear_gemini_history_and_query,
            )

        if st.session_state.gemini_response:
            st.markdown(
                """
            <div class="response-banner response-banner--gemini">
              <span class="response-banner__title">✨ Gemini Response</span>
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.write(st.session_state.gemini_response)


if ingest and uploaded_files:
    if not collection_name:
        st.error("Please select an existing collection or enter a new collection name before ingesting.")
        st.stop()

    saved_files = []
    for up in uploaded_files:
        suffix = Path(up.name).suffix
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.getbuffer())
        tmp.flush()
        tmp.close()
        saved_files.append((tmp.name, Path(up.name).name))

    with st.spinner("Loading documents and creating embeddings — this may take a few minutes"):
        docs = []
        for temp_path, original_name in saved_files:
            docs.extend(load_documents_from_path(temp_path, source_name=original_name))

        chunked_docs = load_and_chunk_document(docs)

        if not chunked_docs:
            st.error("No documents were loaded. Supported: .pdf, .txt, .docx")
        else:
            st.session_state.vector_store = create_vector_store(
                documents=chunked_docs,
                env=env,
                persist_directory=persist_dir,
                collection_name=collection_name,
                allow_duplicates=False,
            )
            st.session_state.ingest_success_msg = {
                "text": "Ingestion complete — embeddings loaded into Chromadb store.",
                "count": len(chunked_docs),
            }
            st.rerun()


if ask and user_query:
    is_vector_store_ready = is_vector_store_exists(
        persist_directory=persist_dir,
        collection_name=query_collection,
    )
    if is_vector_store_ready:
        if st.session_state.vector_store is None:
            st.session_state.vector_store = get_vector_store(
                env=env,
                persist_directory=persist_dir,
                collection_name=collection_name,
            )
    else:
        st.error("⚠️ Please ingest documents first before querying.")

    rag_answered = False
    try:
        if st.session_state.vector_store is not None:
            with st.spinner("Running retrieval and calling Gemini..."):
                chain = build_pipeline(
                    vector_store=st.session_state.vector_store,
                    llm=initialize_llm(env=env),
                )

                history_text = ""
                if st.session_state.chat_history:
                    lines = []
                    for turn in st.session_state.chat_history:
                        prefix = "User" if turn["role"] == "user" else "Assistant"
                        lines.append(f"{prefix}: {turn['content']}")
                    history_text = "\n".join(lines)

                st.session_state.chat_history.append({"role": "user", "content": user_query})

                answer = chain.invoke({"question": user_query, "history": history_text})
                response_text = _normalize_response_text(getattr(answer, "content", answer))
                st.session_state.rag_response = response_text
                st.session_state.chat_history.append({"role": "assistant", "content": response_text})
                rag_answered = True
    except Exception as exc:
        st.error(f"Query failed: {exc}")

    if rag_answered:
        st.rerun()


if ask_gemini and gemini_query:
    gem_answered = False
    try:
        with st.spinner("Calling Gemini..."):
            client = genai.Client(api_key=env["GOOGLE_API_KEY"])
            response = client.models.generate_content(
                model=env["GOOGLE_CHAT_MODEL_NAME"] or "gemini-3.5-flash",
                contents=gemini_query,
            )
            st.session_state.gemini_history.append({"role": "user", "content": gemini_query})
            st.session_state.gemini_history.append({"role": "assistant", "content": response.text})
            st.session_state.gemini_response = response.text
            gem_answered = True
    except Exception as exc:
        st.error(f"Gemini query failed: {exc}")

    if gem_answered:
        st.rerun()
elif ask_gemini and not gemini_query:
    st.warning("Please enter a query before clicking 'Ask Gemini'.")