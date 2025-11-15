"""Tests for document loading."""

import pytest
from pathlib import Path

from src.ingestion.loader import load_documents_from_folder, load_wiki_articles


class TestLoadDocumentsFromFolder:
    """Tests for load_documents_from_folder function."""

    def test_load_basic_files(self, sample_text_files):
        """Test loading basic text files."""
        docs = load_documents_from_folder(str(sample_text_files))

        assert len(docs) == 3
        assert all(doc.text for doc in docs)
        assert all(doc.metadata.get("file_path") for doc in docs)

    def test_load_nonexistent_folder(self):
        """Test loading from non-existent folder."""
        docs = load_documents_from_folder("/nonexistent/path")
        assert len(docs) == 0

    def test_load_filters_extensions(self, temp_dir):
        """Test that only supported extensions are loaded."""
        test_dir = temp_dir / "mixed"
        test_dir.mkdir()

        (test_dir / "valid.txt").write_text("content", encoding="utf-8")
        (test_dir / "invalid.pdf").write_bytes(b"binary")

        docs = load_documents_from_folder(str(test_dir))

        assert len(docs) == 1
        assert docs[0].metadata["file_name"] == "valid.txt"

    def test_load_skips_empty_files(self, temp_dir):
        """Test that empty files are skipped."""
        test_dir = temp_dir / "empty"
        test_dir.mkdir()

        (test_dir / "empty.txt").write_text("", encoding="utf-8")
        (test_dir / "short.txt").write_text("abc", encoding="utf-8")  # Too short
        (test_dir / "valid.txt").write_text("Valid content here", encoding="utf-8")

        docs = load_documents_from_folder(str(test_dir))

        assert len(docs) == 1


class TestLoadWikiArticles:
    """Tests for load_wiki_articles function."""

    def test_load_basic_html(self, sample_html_files):
        """Test loading HTML files."""
        docs = load_wiki_articles(str(sample_html_files))

        assert len(docs) == 1
        assert "Main Title" in docs[0].text
        assert "paragraph with content" in docs[0].text
        assert "should be removed" not in docs[0].text

    def test_load_removes_scripts(self, temp_dir):
        """Test that scripts are removed from HTML."""
        html_dir = temp_dir / "html"
        html_dir.mkdir()

        html = """
        <html>
        <body>
            <p>Content</p>
            <script>malicious code</script>
        </body>
        </html>
        """
        (html_dir / "page.html").write_text(html, encoding="utf-8")

        docs = load_wiki_articles(str(html_dir))

        assert len(docs) == 1
        assert "Content" in docs[0].text
        assert "malicious" not in docs[0].text
