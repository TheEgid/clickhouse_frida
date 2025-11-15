"""Tests for hashing utilities."""

import pytest
from llama_index.core import Document

from src.utils.hashing import hash_string, generate_stable_doc_id


class TestHashString:
    """Tests for hash_string function."""

    def test_hash_string_deterministic(self):
        """Test that hashing is deterministic."""
        text = "test string"
        hash1 = hash_string(text)
        hash2 = hash_string(text)
        assert hash1 == hash2

    def test_hash_string_different_inputs(self):
        """Test that different inputs produce different hashes."""
        hash1 = hash_string("text1")
        hash2 = hash_string("text2")
        assert hash1 != hash2

    def test_hash_string_caching(self):
        """Test that caching works (same object returned)."""
        text = "cached_test"
        hash1 = hash_string(text)
        hash2 = hash_string(text)
        assert hash1 is hash2  # Same object due to lru_cache


class TestGenerateStableDocId:
    """Tests for generate_stable_doc_id function."""

    def test_doc_id_from_url(self):
        """Test ID generation from URL."""
        doc = Document(
            text="content",
            metadata={"url": "https://example.com/page"}
        )
        doc_id = generate_stable_doc_id(doc)
        assert doc_id.startswith("doc_url_")

    def test_doc_id_from_file_path(self):
        """Test ID generation from file path."""
        doc = Document(
            text="content",
            metadata={"file_path": "/path/to/file.txt"}
        )
        doc_id = generate_stable_doc_id(doc)
        assert doc_id.startswith("doc_file_")

    def test_doc_id_from_content(self):
        """Test ID generation from content (fallback)."""
        doc = Document(text="unique content here")
        doc_id = generate_stable_doc_id(doc)
        assert doc_id.startswith("doc_content_")

    def test_doc_id_priority(self):
        """Test that URL takes priority over file_path."""
        doc = Document(
            text="content",
            metadata={
                "url": "https://example.com",
                "file_path": "/path/to/file.txt"
            }
        )
        doc_id = generate_stable_doc_id(doc)
        assert doc_id.startswith("doc_url_")

    def test_doc_id_stability(self):
        """Test that same document produces same ID."""
        doc = Document(
            text="content",
            metadata={"url": "https://example.com"}
        )
        id1 = generate_stable_doc_id(doc)
        id2 = generate_stable_doc_id(doc)
        assert id1 == id2
