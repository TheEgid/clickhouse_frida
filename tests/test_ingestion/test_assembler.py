"""Tests for document assembler."""

import pytest
from llama_index.core import Document

from src.ingestion.assembler import assemble_documents_from_chunks


class TestAssembleDocumentsFromChunks:
    """Tests for assemble_documents_from_chunks function."""

    def test_assemble_basic_chunks(self):
        """Test assembling basic chunks."""
        chunks = [
            Document(
                text="Chunk 1",
                metadata={"url": "http://example.com", "chunk_index": 0}
            ),
            Document(
                text="Chunk 2",
                metadata={"url": "http://example.com", "chunk_index": 1}
            ),
        ]

        result = assemble_documents_from_chunks(chunks)

        assert len(result) == 1
        assert "Chunk 1" in result[0].text
        assert "Chunk 2" in result[0].text
        assert result[0].metadata["chunks_count"] == 2

    def test_assemble_preserves_standalone(self):
        """Test that standalone docs are preserved."""
        docs = [
            Document(text="Standalone", metadata={"source": "test"}),
            Document(text="Another", metadata={"source": "test2"}),
        ]

        result = assemble_documents_from_chunks(docs)

        assert len(result) == 2
        assert result[0].text == "Standalone"
        assert result[1].text == "Another"

    def test_assemble_sorts_by_index(self):
        """Test that chunks are sorted by index."""
        chunks = [
            Document(
                text="Second",
                metadata={"url": "http://test.com", "chunk_index": 1}
            ),
            Document(
                text="First",
                metadata={"url": "http://test.com", "chunk_index": 0}
            ),
            Document(
                text="Third",
                metadata={"url": "http://test.com", "chunk_index": 2}
            ),
        ]

        result = assemble_documents_from_chunks(chunks)

        assert len(result) == 1
        assert result[0].text.index("First") < result[0].text.index("Second")
        assert result[0].text.index("Second") < result[0].text.index("Third")

    def test_assemble_multiple_urls(self):
        """Test assembling chunks from multiple URLs."""
        chunks = [
            Document(text="A1", metadata={"url": "http://a.com", "chunk_index": 0}),
            Document(text="A2", metadata={"url": "http://a.com", "chunk_index": 1}),
            Document(text="B1", metadata={"url": "http://b.com", "chunk_index": 0}),
            Document(text="B2", metadata={"url": "http://b.com", "chunk_index": 1}),
        ]

        result = assemble_documents_from_chunks(chunks)

        assert len(result) == 2
        urls = {doc.metadata["url"] for doc in result}
        assert urls == {"http://a.com", "http://b.com"}
