"""Automated tests for rag_engine covering extraction, chunking, ChromaDB, and RAG prompts."""

from __future__ import annotations

import io
import math
from pathlib import Path
from unittest.mock import patch

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_engine import (
    ChunkingConfig,
    build_rag_messages,
    chunk_documents,
    clear_collection,
    delete_source_from_collection,
    extract_documents_from_bytes,
    get_collection_stats,
    get_vectorstore,
    index_uploaded_files,
    normalize_api_key,
    retrieve_context,
    stream_rag_answer,
    validate_openrouter_key,
)


class DeterministicMockEmbeddings(Embeddings):
    """Lightweight deterministic 8-dim embeddings for offline ChromaDB tests."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 8
        for idx, ch in enumerate(text.encode("utf-8")):
            vec[idx % 8] += (ch % 31) / 31.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_extract_and_chunk_text_and_docx() -> None:
    md_docs = extract_documents_from_bytes("notes.md", b"# Heading\n\nChromaDB stores vectors locally.")
    assert len(md_docs) == 1
    assert md_docs[0].metadata["source"] == "notes.md"
    assert md_docs[0].metadata["file_type"] == "md"
    assert "file_hash" in md_docs[0].metadata

    buf = io.BytesIO()
    docx = DocxDocument()
    docx.add_paragraph("OpenRouter provides unified access to LLM models.")
    docx.save(buf)
    docx_docs = extract_documents_from_bytes("guide.docx", buf.getvalue())
    assert len(docx_docs) == 1
    assert "OpenRouter" in docx_docs[0].page_content

    chunks = chunk_documents(
        [Document(page_content="word " * 120, metadata={"source": "sample.txt"})],
        ChunkingConfig(chunk_size=120, chunk_overlap=20),
    )
    assert len(chunks) > 1
    assert chunks[0].metadata["chunk_index"] == 0


def test_index_retrieve_delete_and_clear_chromadb(tmp_path: Path) -> None:
    db_dir = str(tmp_path / "chroma_test")
    mock_embed = DeterministicMockEmbeddings()

    with patch("rag_engine.get_embeddings", return_value=mock_embed):
        result = index_uploaded_files(
            files=[
                ("rag.txt", b"ChromaDB is an open-source vector database used for RAG retrieval."),
                ("openrouter.md", b"OpenRouter routes requests to GPT-4o, Claude, and Gemini."),
            ],
            api_key="sk-or-test",
            embedding_model="openai/text-embedding-3-small",
            chunking_config=ChunkingConfig(chunk_size=200, chunk_overlap=20),
            persist_directory=db_dir,
            collection_name="test_col",
        )
        assert result.files_processed == 2
        assert result.chunks_created == 2

        # Duplicate upload should be skipped
        dup_result = index_uploaded_files(
            files=[("rag.txt", b"ChromaDB is an open-source vector database used for RAG retrieval.")],
            api_key="sk-or-test",
            embedding_model="openai/text-embedding-3-small",
            persist_directory=db_dir,
            collection_name="test_col",
        )
        assert dup_result.files_skipped == ["rag.txt"]
        assert dup_result.chunks_created == 0

        stats = get_collection_stats(db_dir, "test_col")
        assert stats.total_chunks == 2
        assert {s["source"] for s in stats.sources} == {"rag.txt", "openrouter.md"}

        vs = get_vectorstore("sk-or-test", "openai/text-embedding-3-small", db_dir, "test_col")
        hits = retrieve_context(vs, "vector database", top_k=2)
        assert len(hits) == 2

        deleted = delete_source_from_collection("rag.txt", db_dir, "test_col")
        assert deleted == 1
        assert get_collection_stats(db_dir, "test_col").total_chunks == 1

        clear_collection(db_dir, "test_col")
        assert get_collection_stats(db_dir, "test_col").total_chunks == 0


def test_build_rag_messages_includes_citations_and_history() -> None:
    retrieved = [
        (Document(page_content="ChromaDB persists embeddings.", metadata={"source": "db.pdf", "page": 3}), 0.91)
    ]
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! Ask me about your files."},
    ]
    msgs = build_rag_messages("Where are embeddings stored?", retrieved, chat_history=history)
    assert len(msgs) == 4
    assert "db.pdf, Page 3" in msgs[-1].content
    assert "ChromaDB persists embeddings." in msgs[-1].content


def test_stream_rag_answer_with_mock_openrouter(tmp_path: Path) -> None:
    db_dir = str(tmp_path / "chroma_stream")
    mock_embed = DeterministicMockEmbeddings()

    class FakeChunk:
        def __init__(self, content: str) -> None:
            self.content = content

    class FakeLLM:
        def stream(self, messages):  # noqa: ANN001, ANN202
            assert len(messages) >= 2
            yield FakeChunk("ChromaDB ")
            yield FakeChunk("stores chunks.")

    with (
        patch("rag_engine.get_embeddings", return_value=mock_embed),
        patch("rag_engine.get_chat_model", return_value=FakeLLM()),
    ):
        index_uploaded_files(
            files=[("info.txt", b"ChromaDB stores chunks for semantic search.")],
            api_key="sk-or-test",
            embedding_model="openai/text-embedding-3-small",
            persist_directory=db_dir,
            collection_name="stream_col",
        )
        stream, sources = stream_rag_answer(
            query="What does ChromaDB store?",
            api_key="sk-or-test",
            chat_model_name="openai/gpt-4o-mini",
            embedding_model_name="openai/text-embedding-3-small",
            persist_directory=db_dir,
            collection_name="stream_col",
        )
        answer = "".join(stream)
        assert answer == "ChromaDB stores chunks."
        assert len(sources) == 1
        assert sources[0]["source"] == "info.txt"


def test_normalize_and_validate_openrouter_key() -> None:
    assert normalize_api_key('  "Bearer sk-or-v1-abc123"  ') == "sk-or-v1-abc123"

    class FakeResponse:
        def __init__(self, status_code: int, body: dict) -> None:
            self.status_code = status_code
            self._body = body

        def json(self) -> dict:
            return self._body

    with patch("rag_engine.httpx.get", return_value=FakeResponse(200, {"data": {"label": "Dev Key"}})) as mock_get:
        ok, msg = validate_openrouter_key("Bearer sk-or-v1-abc123")
        assert ok is True
        assert "Dev Key" in msg
        assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer sk-or-v1-abc123"

    with patch(
        "rag_engine.httpx.get",
        return_value=FakeResponse(401, {"error": {"message": "Invalid credentials"}}),
    ):
        ok, msg = validate_openrouter_key("sk-or-v1-bad")
        assert ok is False
        assert "Invalid credentials" in msg

