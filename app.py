"""Streamlit frontend for the OpenRouter + LangChain + ChromaDB RAG Chatbot."""

from __future__ import annotations

import streamlit as st

from rag_engine import (
    CUSTOM_MODEL_OPTION,
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    POPULAR_CHAT_MODELS,
    POPULAR_EMBEDDING_MODELS,
    ChunkingConfig,
    clear_collection,
    delete_source_from_collection,
    get_collection_stats,
    index_uploaded_files,
    normalize_api_key,
    stream_rag_answer,
    validate_openrouter_key,
)

st.set_page_config(
    page_title="OpenRouter RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize Streamlit session state keys once."""
    defaults = {
        "openrouter_api_key": "",
        "key_status": None,  # tuple[bool, str] | None
        "messages": [],
        "active_view": "📄 Upload & Process Documents",
        "last_ingestion": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sidebar() -> dict:
    """Render the left sidebar with OpenRouter API key input, settings, and ChromaDB controls."""
    with st.sidebar:
        st.header("🔑 OpenRouter Configuration")

        api_key_input = st.text_input(
            "OpenRouter API Key",
            value=st.session_state["openrouter_api_key"],
            type="password",
            placeholder="sk-or-v1-...",
            help="Stored only in your current browser session. Never written to disk.",
        )

        normalized_input = normalize_api_key(api_key_input)
        if normalized_input != st.session_state["openrouter_api_key"]:
            st.session_state["openrouter_api_key"] = normalized_input
            st.session_state["key_status"] = None

        col_verify, col_clear = st.columns(2)
        with col_verify:
            if st.button("Verify Key", use_container_width=True):
                with st.spinner("Checking key..."):
                    st.session_state["key_status"] = validate_openrouter_key(
                        st.session_state["openrouter_api_key"]
                    )
        with col_clear:
            if st.button("Clear Key", use_container_width=True):
                st.session_state["openrouter_api_key"] = ""
                st.session_state["key_status"] = None
                st.rerun()

        if st.session_state["key_status"] is not None:
            is_valid, msg = st.session_state["key_status"]
            if is_valid:
                st.success(msg)
            else:
                st.error(msg)
        elif st.session_state["openrouter_api_key"]:
            st.info("API key entered for this session.")
        else:
            st.warning("Enter your OpenRouter API key to embed documents and chat.")

        st.divider()
        st.subheader("🤖 Models (OpenRouter)")

        chat_choice = st.selectbox(
            "Chat Model",
            options=POPULAR_CHAT_MODELS + [CUSTOM_MODEL_OPTION],
            index=0,
        )
        if chat_choice == CUSTOM_MODEL_OPTION:
            chat_model = st.text_input(
                "Custom Chat Model ID",
                value="openai/gpt-4o-mini",
                help="Enter any OpenRouter model slug, e.g. mistralai/mistral-large",
            ).strip()
        else:
            chat_model = chat_choice

        embed_choice = st.selectbox(
            "Embedding Model",
            options=POPULAR_EMBEDDING_MODELS + [CUSTOM_MODEL_OPTION],
            index=0,
        )
        if embed_choice == CUSTOM_MODEL_OPTION:
            embedding_model = st.text_input(
                "Custom Embedding Model ID",
                value="openai/text-embedding-3-small",
            ).strip()
        else:
            embedding_model = embed_choice

        st.divider()
        st.subheader("⚙️ Chunking & Retrieval")

        chunk_size = st.slider("Chunk Size (chars)", min_value=200, max_value=3000, value=1000, step=100)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            min_value=0,
            max_value=min(500, chunk_size - 50),
            value=min(200, chunk_size - 50),
            step=25,
        )
        top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=12, value=4, step=1)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
        max_tokens = st.slider("Max Response Tokens", min_value=256, max_value=4096, value=1024, step=128)

        st.divider()
        st.subheader("🗄️ ChromaDB Knowledge Base")
        stats = get_collection_stats(DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME)
        st.caption(f"Stored chunks: **{stats.total_chunks}** | Documents: **{len(stats.sources)}**")

        if stats.sources:
            with st.expander("Indexed Documents", expanded=False):
                for item in stats.sources:
                    src_col, del_col = st.columns([4, 1])
                    with src_col:
                        st.markdown(f"`{item['source']}` ({item['chunks']} chunks)")
                    with del_col:
                        if st.button("🗑️", key=f"del_sidebar_{item['source']}", help=f"Remove {item['source']}"):
                            delete_source_from_collection(
                                item["source"], DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME
                            )
                            st.rerun()

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Reset ChromaDB", use_container_width=True, disabled=stats.total_chunks == 0):
                clear_collection(DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME)
                st.session_state["last_ingestion"] = None
                st.rerun()
        with btn_col2:
            if st.button("Clear Chat", use_container_width=True, disabled=len(st.session_state["messages"]) == 0):
                st.session_state["messages"] = []
                st.rerun()

    return {
        "api_key": st.session_state["openrouter_api_key"],
        "chat_model": chat_model,
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def render_upload_view(cfg: dict) -> None:
    """Render the Document Upload, Chunking, Embedding, and ChromaDB indexing view."""
    st.subheader("1. Upload & Process Documents into ChromaDB")
    st.markdown(
        "Upload your documents below. The pipeline extracts text, splits it into chunks "
        "(`RecursiveCharacterTextSplitter`), generates vector embeddings via **OpenRouter**, "
        "and persists them locally in **ChromaDB**."
    )

    uploaded_files = st.file_uploader(
        "Choose documents to index",
        type=["pdf", "txt", "md", "docx", "csv"],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, Markdown, DOCX, CSV",
    )

    opt_col1, opt_col2 = st.columns([2, 1])
    with opt_col1:
        skip_duplicates = st.checkbox(
            "Skip files already indexed in ChromaDB (matched by file hash)",
            value=True,
        )
    with opt_col2:
        st.caption(
            f"Chunk size: **{cfg['chunk_size']}** | Overlap: **{cfg['chunk_overlap']}** | "
            f"Embeddings: `{cfg['embedding_model']}`"
        )

    process_disabled = not uploaded_files or not cfg["api_key"] or not cfg["embedding_model"]
    if not cfg["api_key"] and uploaded_files:
        st.warning("Please enter your OpenRouter API key in the left sidebar before processing.")

    if st.button("🚀 Process, Chunk, Embed & Store in ChromaDB", type="primary", disabled=process_disabled):
        file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]
        progress_bar = st.progress(0.0, text="Starting ingestion pipeline...")
        try:
            result = index_uploaded_files(
                files=file_payloads,
                api_key=cfg["api_key"],
                embedding_model=cfg["embedding_model"],
                chunking_config=ChunkingConfig(
                    chunk_size=cfg["chunk_size"],
                    chunk_overlap=cfg["chunk_overlap"],
                ),
                persist_directory=DEFAULT_CHROMA_DIR,
                collection_name=DEFAULT_COLLECTION_NAME,
                skip_duplicates=skip_duplicates,
                progress_callback=lambda pct, msg: progress_bar.progress(pct, text=msg),
            )
            st.session_state["last_ingestion"] = result
            if result.chunks_created > 0:
                st.success(
                    f"Indexed **{result.chunks_created}** chunks from **{result.files_processed}** "
                    f"file(s) into ChromaDB!"
                )
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Failed during document processing/embedding: {exc}")

    last_result = st.session_state.get("last_ingestion")
    if last_result is not None:
        if last_result.files_skipped:
            st.info(f"Skipped duplicate file(s): {', '.join(last_result.files_skipped)}")
        if last_result.failed_files:
            for fname, err in last_result.failed_files.items():
                st.error(f"Failed `{fname}`: {err}")
        if last_result.chunk_previews:
            with st.expander("🔍 Preview Generated Chunks (First 10)", expanded=True):
                for item in last_result.chunk_previews:
                    st.markdown(
                        f"**{item['source']}** · Page `{item['page']}` · "
                        f"Chunk `{item['chunk_index']}` · {item['characters']} chars"
                    )
                    st.code(item["preview"], language="text")

    stats = get_collection_stats(DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME)
    if stats.sources:
        st.divider()
        st.markdown("### Indexed Knowledge Base")
        for item in stats.sources:
            c1, c2, c3 = st.columns([5, 2, 1])
            c1.markdown(f"📄 **{item['source']}** (`{item['file_type'] or 'doc'}`)")
            c2.markdown(f"**{item['chunks']}** chunks")
            if c3.button("Remove", key=f"del_main_{item['source']}"):
                delete_source_from_collection(item["source"], DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME)
                st.rerun()

        if st.button("💬 Ask Questions Now →", type="secondary"):
            st.session_state["active_view"] = "💬 Ask Questions (RAG Chat)"
            st.rerun()


def render_chat_view(cfg: dict) -> None:
    """Render the RAG Chatbot conversation view with streaming answers and source citations."""
    st.subheader("2. Ask Questions About Your Documents")

    stats = get_collection_stats(DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME)

    if not cfg["api_key"]:
        st.warning("Enter your **OpenRouter API Key** in the left sidebar to start chatting.")
    elif stats.total_chunks == 0:
        st.info(
            "ChromaDB is currently empty. Switch to **📄 Upload & Process Documents** to upload "
            "and index your files first."
        )

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander(f"📚 Retrieved Sources ({len(message['sources'])} chunks)"):
                    for idx, src in enumerate(message["sources"], start=1):
                        page_str = f" | Page {src['page']}" if src.get("page") is not None else ""
                        st.markdown(
                            f"**[{idx}] {src['source']}{page_str}** "
                            f"(Relevance: `{src['score']}`)"
                        )
                        st.caption(src["content"])

    chat_disabled = not cfg["api_key"] or not cfg["chat_model"] or stats.total_chunks == 0
    prompt = st.chat_input(
        "Ask a question about your uploaded documents...",
        disabled=chat_disabled,
    )

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                history_before = st.session_state["messages"][:-1]
                token_stream, sources = stream_rag_answer(
                    query=prompt,
                    api_key=cfg["api_key"],
                    chat_model_name=cfg["chat_model"],
                    embedding_model_name=cfg["embedding_model"],
                    top_k=cfg["top_k"],
                    temperature=cfg["temperature"],
                    max_tokens=cfg["max_tokens"],
                    chat_history=history_before,
                    persist_directory=DEFAULT_CHROMA_DIR,
                    collection_name=DEFAULT_COLLECTION_NAME,
                )
                full_response = st.write_stream(token_stream)
                if sources:
                    with st.expander(f"📚 Retrieved Sources ({len(sources)} chunks)"):
                        for idx, src in enumerate(sources, start=1):
                            page_str = f" | Page {src['page']}" if src.get("page") is not None else ""
                            st.markdown(
                                f"**[{idx}] {src['source']}{page_str}** "
                                f"(Relevance: `{src['score']}`)"
                            )
                            st.caption(src["content"])

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": full_response,
                        "sources": sources,
                    }
                )
            except Exception as exc:
                st.error(f"Error generating answer from OpenRouter / ChromaDB: {exc}")


def main() -> None:
    """Entry point for the Streamlit RAG application."""
    init_session_state()
    cfg = render_sidebar()

    st.title("📚 RAG Document Chatbot")
    st.caption("Powered by Streamlit · LangChain · OpenRouter · ChromaDB")

    stats = get_collection_stats(DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME)
    m1, m2, m3 = st.columns(3)
    m1.metric("OpenRouter API Key", "Configured" if cfg["api_key"] else "Missing")
    m2.metric("Indexed Documents", len(stats.sources))
    m3.metric("ChromaDB Chunks", stats.total_chunks)

    selected_view = st.radio(
        "Workspace",
        options=["📄 Upload & Process Documents", "💬 Ask Questions (RAG Chat)"],
        index=0 if st.session_state["active_view"] == "📄 Upload & Process Documents" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state["active_view"] = selected_view
    st.divider()

    if selected_view == "📄 Upload & Process Documents":
        render_upload_view(cfg)
    else:
        render_chat_view(cfg)


if __name__ == "__main__":
    main()
