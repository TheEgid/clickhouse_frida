"""Tests for text processing utilities."""

import pytest

from src.utils.text_processing import (
    lemmatize_text,
    clean_text,
    truncate_text,
    extract_sentences,
)


class TestLemmatizeText:
    """Tests for lemmatize_text function."""

    def test_lemmatize_basic(self):
        """Test basic lemmatization."""
        # Note: Results depend on pymorphy3 analyzer
        text = "машинное обучение"
        result = lemmatize_text(text)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_lemmatize_empty(self):
        """Test empty string handling."""
        assert lemmatize_text("") == ""
        assert lemmatize_text("   ") == ""

    def test_lemmatize_english(self):
        """Test with English text (may not lemmatize properly)."""
        text = "running quickly"
        result = lemmatize_text(text)
        # Should at least return something
        assert isinstance(result, str)


class TestCleanText:
    """Tests for clean_text function."""

    def test_clean_extra_whitespace(self):
        """Test whitespace cleaning."""
        text = "text   with    extra     spaces"
        result = clean_text(text)
        assert "   " not in result
        assert result == "text with extra spaces"

    def test_clean_newlines(self):
        """Test newline handling."""
        text = "line1\n\n\nline2"
        result = clean_text(text)
        assert result == "line1 line2"

    def test_clean_preserve_single_spaces(self):
        """Test that single spaces are preserved."""
        text = "normal text here"
        result = clean_text(text)
        assert result == text


class TestTruncateText:
    """Tests for truncate_text function."""

    def test_truncate_long_text(self):
        """Test truncating long text."""
        text = "a" * 2000
        result = truncate_text(text, max_length=100)
        assert len(result) == 100
        assert result.endswith("...")

    def test_truncate_short_text(self):
        """Test that short text is not truncated."""
        text = "short text"
        result = truncate_text(text, max_length=100)
        assert result == text

    def test_truncate_custom_suffix(self):
        """Test custom suffix."""
        text = "a" * 100
        result = truncate_text(text, max_length=50, suffix="[...]")
        assert result.endswith("[...]")


class TestExtractSentences:
    """Tests for extract_sentences function."""

    def test_extract_basic(self):
        """Test basic sentence extraction."""
        text = "First sentence. Second sentence. Third sentence."
        result = extract_sentences(text, max_sentences=2)
        assert len(result) == 2
        assert result[0] == "First sentence"

    def test_extract_less_than_max(self):
        """Test when text has fewer sentences than max."""
        text = "Only one sentence."
        result = extract_sentences(text, max_sentences=5)
        assert len(result) == 1
