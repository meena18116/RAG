"""Core RAG pipeline engine powered by LangChain, OpenRouter, and ChromaDB."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import chromadb
import httpx
import truststore
from docx import Document as DocxDocument

try:
    # Trust the host OS certificate store (fixes Windows TLS/proxy root CAs for httpx/OpenAI/OpenRouter).
    truststore.inject_into_ssl()
except Exception:
    pass
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHROMA_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "rag_documents"
CUSTOM_MODEL_OPTION = "Custom model ID..."

POPULAR_CHAT_MODELS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "anthropic/claude-sonnet-4.5",
    "google/gemini-2.5-flash",
    "meta-llama/llama-3.3-70b-instruct",
    "deepseek/deepseek-chat",
]

POPULAR_EMBEDDING_MODELS = [
    "openai/text-embedding-3-small",
    "openai/text-embedding-3-large",
    "google/gemini-embedding-001",
    "qwen/qwen3-embedding-8b",
]

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".csv"}

RAG_SYSTEM_PROMPT = (
    "You are a helpful, accurate document-answering assistant. "
    "Answer the user's question using ONLY the provided document context when the "
    "answer is present there. Always cite the source filename (and page number if "
    "available) for facts you state. If the provided context does not contain enough "
    "information to answer the question, state clearly what is missing instead of "
    "fabricating facts."
)


@dataclass
class ChunkingConfig:
    """Configuration for document text splitting."""

    chunk_size: int = 1000
    chunk_overlap: int = 200


@dataclass
class IngestionResult:
    """Summary returned after processing and indexing uploaded documents."""

    files_processed: int = 0
    files_skipped: list[str] = field(default_factory=list)
    failed_files: dict[str, str] = field(default_factory=dict)
    raw_documents_count: int = 0
    chunks_created: int = 0
    chunk_previews: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CollectionStats:
    """Metadata summary of documents currently persisted in ChromaDB."""

    total_chunks: int = 0
    sources: list[dict[str, Any]] = field(default_factory=list)


def normalize_api_key(api_key: str) -> str:
    """Normalize pasted OpenRouter API keys by trimming whitespace, quotes, and Bearer prefix."""
    cleaned = api_key.strip().strip('"').strip("'")
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    return cleaned


def validate_openrouter_key(api_key: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Verify an OpenRouter API key against OpenRouter's key inspection endpoint."""
    cleaned = normalize_api_key(api_key)
    if not cleaned:
        return False, "Please enter an OpenRouter API key."

    try:
        response = httpx.get(
            f"{OPENROUTER_BASE_URL}/key",
            headers={"Authorization": f"Bearer {cleaned}"},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return False, f"Network error while verifying key: {exc}"

    try:
        payload = response.json()
    except ValueError:
        payload = {}

    if response.status_code == 200:
        data = payload.get("data") or {}
        label = data.get("label") or "OpenRouter Key"
        return True, f"Verified ({label})"

    error_msg = ""
    if isinstance(payload.get("error"), dict):
        error_msg = str(payload["error"].get("message", "")).strip()

    if response.status_code in (401, 403):
        detail = f" ({error_msg})" if error_msg else ""
        return False, f"Invalid or unauthorized OpenRouter API key{detail}."

    detail = f": {error_msg}" if error_msg else ""
    return False, f"OpenRouter returned HTTP {response.status_code}{detail}."


def _compute_file_hash(file_bytes: bytes) -> str:
    """Return a short SHA-256 digest used to deduplicate identical uploads."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def _decode_text_bytes(file_bytes: bytes) -> str:
    """Decode uploaded text bytes with UTF-8 first and Latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def _extract_pdf(file_name: str, file_bytes: bytes) -> list[Document]:
    """Extract per-page text from a PDF byte payload."""
    reader = PdfReader(io.BytesIO(file_bytes))
    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file_name, "page": page_num, "file_type": "pdf"},
                )
            )
    return docs


def _extract_docx(file_name: str, file_bytes: bytes) -> list[Document]:
    """Extract paragraphs and table rows from a DOCX byte payload."""
    doc = DocxDocument(io.BytesIO(file_bytes))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return []
    return [
        Document(
            page_content=full_text,
            metadata={"source": file_name, "file_type": "docx"},
        )
    ]


def _extract_plain_text(file_name: str, file_bytes: bytes, ext: str) -> list[Document]:
    """Extract text from TXT, Markdown, or CSV files."""
    text = _decode_text_bytes(file_bytes).strip()
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={"source": file_name, "file_type": ext.lstrip(".")},
        )
    ]


def extract_documents_from_bytes(file_name: str, file_bytes: bytes) -> list[Document]:
    """Load an uploaded file into LangChain Documents with source metadata."""
    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        docs = _extract_pdf(file_name, file_bytes)
    elif ext == ".docx":
        docs = _extract_docx(file_name, file_bytes)
    else:
        docs = _extract_plain_text(file_name, file_bytes, ext)

    file_hash = _compute_file_hash(file_bytes)
    for doc in docs:
        doc.metadata["file_hash"] = file_hash
    return docs


def chunk_documents(
    documents: list[Document],
    config: ChunkingConfig | None = None,
) -> list[Document]:
    """Split extracted Documents into overlapping chunks for vector indexing."""
    if not documents:
        return []
    cfg = config or ChunkingConfig()
    overlap = min(cfg.chunk_overlap, max(0, cfg.chunk_size - 1))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def get_embeddings(api_key: str, embedding_model: str) -> OpenAIEmbeddings:
    """Create an OpenRouter-backed OpenAIEmbeddings client."""
    cleaned_key = normalize_api_key(api_key)
    if not cleaned_key:
        raise ValueError("OpenRouter API key is required for embeddings.")
    return OpenAIEmbeddings(
        model=embedding_model,
        base_url=OPENROUTER_BASE_URL,
        api_key=cleaned_key,
        # OpenRouter routes non-OpenAI embedding models too; skip local tiktoken length check.
        check_embedding_ctx_length=False,
    )


def _get_chroma_client(persist_directory: str = DEFAULT_CHROMA_DIR) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client without requiring an embedding function."""
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=persist_directory)


def get_vectorstore(
    api_key: str,
    embedding_model: str,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Return a LangChain Chroma vector store bound to OpenRouter embeddings."""
    embeddings = get_embeddings(api_key=api_key, embedding_model=embedding_model)
    client = _get_chroma_client(persist_directory)
    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )


def get_collection_stats(
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> CollectionStats:
    """Inspect ChromaDB directly to report stored chunk counts and source files."""
    db_path = Path(persist_directory)
    if not db_path.exists():
        return CollectionStats()

    client = _get_chroma_client(persist_directory)
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        return CollectionStats()

    total_chunks = collection.count()
    if total_chunks == 0:
        return CollectionStats()

    records = collection.get(include=["metadatas"])
    by_source: dict[str, dict[str, Any]] = {}
    for meta in records.get("metadatas") or []:
        if not meta:
            continue
        source = str(meta.get("source", "Unknown"))
        entry = by_source.setdefault(
            source,
            {
                "source": source,
                "chunks": 0,
                "file_hash": meta.get("file_hash", ""),
                "file_type": meta.get("file_type", ""),
            },
        )
        entry["chunks"] += 1

    sources = sorted(by_source.values(), key=lambda item: item["source"].lower())
    return CollectionStats(total_chunks=total_chunks, sources=sources)


def delete_source_from_collection(
    source_name: str,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Delete all chunks belonging to a given source filename from ChromaDB."""
    client = _get_chroma_client(persist_directory)
    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        return 0

    existing = collection.get(where={"source": source_name}, include=[])
    ids = existing.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def clear_collection(
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> None:
    """Remove all stored documents from the ChromaDB collection."""
    db_path = Path(persist_directory)
    if not db_path.exists():
        return
    client = _get_chroma_client(persist_directory)
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass


def index_uploaded_files(
    files: list[tuple[str, bytes]],
    api_key: str,
    embedding_model: str,
    chunking_config: ChunkingConfig | None = None,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    skip_duplicates: bool = True,
    progress_callback: Callable[[float, str], None] | None = None,
) -> IngestionResult:
    """Extract, chunk, embed via OpenRouter, and persist uploaded files in ChromaDB."""
    result = IngestionResult()
    if not files:
        return result

    def report(fraction: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(min(max(fraction, 0.0), 1.0), message)

    stats = get_collection_stats(persist_directory, collection_name)
    existing_hashes = {s["file_hash"] for s in stats.sources if s.get("file_hash")}

    extracted_docs: list[Document] = []
    total_files = len(files)

    for idx, (file_name, file_bytes) in enumerate(files, start=1):
        report(0.05 + 0.30 * (idx / total_files), f"Extracting text from {file_name}...")
        file_hash = _compute_file_hash(file_bytes)
        if skip_duplicates and file_hash in existing_hashes:
            result.files_skipped.append(file_name)
            continue

        try:
            docs = extract_documents_from_bytes(file_name, file_bytes)
        except Exception as exc:
            result.failed_files[file_name] = str(exc)
            continue

        if not docs:
            result.failed_files[file_name] = "No extractable text found in file."
            continue

        existing_hashes.add(file_hash)
        extracted_docs.extend(docs)
        result.files_processed += 1

    result.raw_documents_count = len(extracted_docs)
    if not extracted_docs:
        report(1.0, "No new chunks to index.")
        return result

    report(0.45, f"Chunking {len(extracted_docs)} extracted section(s)...")
    chunks = chunk_documents(extracted_docs, chunking_config)
    result.chunks_created = len(chunks)

    for chunk in chunks[:10]:
        result.chunk_previews.append(
            {
                "source": chunk.metadata.get("source", "Unknown"),
                "page": chunk.metadata.get("page", "-"),
                "chunk_index": chunk.metadata.get("chunk_index", 0),
                "characters": len(chunk.page_content),
                "preview": chunk.page_content[:240],
            }
        )

    report(0.60, f"Generating embeddings for {len(chunks)} chunks via OpenRouter & saving to ChromaDB...")
    vectorstore = get_vectorstore(
        api_key=api_key,
        embedding_model=embedding_model,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    batch_size = 64
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch = chunks[start : start + batch_size]
        vectorstore.add_documents(batch)
        report(
            0.60 + 0.38 * ((batch_idx + 1) / total_batches),
            f"Indexed batch {batch_idx + 1}/{total_batches} into ChromaDB...",
        )

    report(1.0, f"Successfully indexed {len(chunks)} chunks into ChromaDB.")
    return result


def get_chat_model(
    api_key: str,
    model_name: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> ChatOpenRouter:
    """Instantiate LangChain's native ChatOpenRouter model with the user's API key."""
    cleaned_key = normalize_api_key(api_key)
    if not cleaned_key:
        raise ValueError("OpenRouter API key is required for chat.")
    return ChatOpenRouter(
        model=model_name,
        api_key=cleaned_key,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=2,
    )


def retrieve_context(
    vectorstore: Chroma,
    query: str,
    top_k: int = 4,
) -> list[tuple[Document, float]]:
    """Retrieve the top-k relevant document chunks and similarity scores from ChromaDB."""
    return vectorstore.similarity_search_with_relevance_scores(query, k=top_k)


def format_context_for_prompt(retrieved_docs: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks with source and page citations for the LLM prompt."""
    if not retrieved_docs:
        return "No relevant document context was found in ChromaDB."

    formatted_blocks: list[str] = []
    for idx, (doc, score) in enumerate(retrieved_docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        location = f"{source}, Page {page}" if page is not None else f"{source}"
        formatted_blocks.append(
            f"[{idx}] Source: {location} (relevance: {score:.3f})\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_blocks)


def build_rag_messages(
    query: str,
    retrieved_docs: list[tuple[Document, float]],
    chat_history: list[dict[str, Any]] | None = None,
    max_history_turns: int = 6,
) -> list[BaseMessage]:
    """Assemble system prompt, recent conversation history, and retrieved context."""
    messages: list[BaseMessage] = [SystemMessage(content=RAG_SYSTEM_PROMPT)]

    if chat_history:
        recent = chat_history[-(max_history_turns * 2) :]
        for turn in recent:
            role = turn.get("role")
            content = str(turn.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

    context_text = format_context_for_prompt(retrieved_docs)
    user_prompt = (
        f"Document Context:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer clearly based on the context above and cite your sources."
    )
    messages.append(HumanMessage(content=user_prompt))
    return messages


def _extract_chunk_text(content: Any) -> str:
    """Normalize string or structured content blocks from streaming chunks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def stream_rag_answer(
    query: str,
    api_key: str,
    chat_model_name: str,
    embedding_model_name: str,
    top_k: int = 4,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    chat_history: list[dict[str, Any]] | None = None,
    persist_directory: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> tuple[Iterator[str], list[dict[str, Any]]]:
    """Retrieve ChromaDB context and return a token stream plus serialized sources."""
    vectorstore = get_vectorstore(
        api_key=api_key,
        embedding_model=embedding_model_name,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    retrieved = retrieve_context(vectorstore, query=query, top_k=top_k)
    messages = build_rag_messages(query, retrieved, chat_history=chat_history)
    llm = get_chat_model(
        api_key=api_key,
        model_name=chat_model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    sources_payload = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page"),
            "chunk_index": doc.metadata.get("chunk_index"),
            "score": round(float(score), 3),
            "content": doc.page_content,
        }
        for doc, score in retrieved
    ]

    def token_generator() -> Iterator[str]:
        for chunk in llm.stream(messages):
            text = _extract_chunk_text(chunk.content)
            if text:
                yield text

    return token_generator(), sources_payload
