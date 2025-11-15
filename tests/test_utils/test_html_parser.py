"""Tests for HTML parsing utilities."""

import pytest

from src.utils.html_parser import (
    extract_wiki_text_from_html,
    extract_title_from_html,
    extract_links_from_html,
)


class TestExtractWikiText:
    """Tests for extract_wiki_text_from_html function."""

    def test_extract_basic_html(self):
        """Test basic HTML extraction."""
        html = """
        <html>
        <body>
            <p>First paragraph.</p>
            <p>Second paragraph.</p>
        </body>
        </html>
        """
        result = extract_wiki_text_from_html(html)
        assert "First paragraph" in result
        assert "Second paragraph" in result

    def test_extract_removes_scripts(self):
        """Test that scripts are removed."""
        html = """
        <html>
        <body>
            <p>Content</p>
            <script>alert('test');</script>
        </body>
        </html>
        """
        result = extract_wiki_text_from_html(html)
        assert "Content" in result
        assert "alert" not in result

    def test_extract_removes_styles(self):
        """Test that styles are removed."""
        html = """
        <html>
        <head><style>.test { color: red; }</style></head>
        <body><p>Content</p></body>
        </html>
        """
        result = extract_wiki_text_from_html(html)
        assert "Content" in result
        assert "color: red" not in result

    def test_extract_preserves_headers(self):
        """Test that headers are extracted."""
        html = """
        <html>
        <body>
            <h1>Main Title</h1>
            <h2>Subtitle</h2>
            <p>Content</p>
        </body>
        </html>
        """
        result = extract_wiki_text_from_html(html)
        assert "Main Title" in result
        assert "Subtitle" in result


class TestExtractTitle:
    """Tests for extract_title_from_html function."""

    def test_extract_from_title_tag(self):
        """Test extraction from <title> tag."""
        html = "<html><head><title>Page Title</title></head></html>"
        result = extract_title_from_html(html)
        assert result == "Page Title"

    def test_extract_from_h1(self):
        """Test fallback to <h1> tag."""
        html = "<html><body><h1>Header Title</h1></body></html>"
        result = extract_title_from_html(html)
        assert result == "Header Title"

    def test_extract_empty(self):
        """Test empty result when no title found."""
        html = "<html><body><p>No title</p></body></html>"
        result = extract_title_from_html(html)
        assert result == ""


class TestExtractLinks:
    """Tests for extract_links_from_html function."""

    def test_extract_basic_links(self):
        """Test basic link extraction."""
        html = """
        <html>
        <body>
            <a href="https://example.com">Link 1</a>
            <a href="/page2">Link 2</a>
        </body>
        </html>
        """
        result = extract_links_from_html(html)
        assert "https://example.com" in result
        assert "/page2" in result

    def test_extract_ignores_anchors(self):
        """Test that anchor links are ignored."""
        html = '<a href="#section">Anchor</a>'
        result = extract_links_from_html(html)
        assert len(result) == 0
