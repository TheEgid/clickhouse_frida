"""HTML parsing utilities for wiki articles."""

import re
import logging
from typing import List

logger = logging.getLogger(__name__)


def extract_wiki_text_from_html(html: str) -> str:
    """Lightweight parser for Wikipedia-like HTML exports.

    Extracts text from common tags and removes boilerplate.
    Uses BeautifulSoup if available, falls back to regex otherwise.

    Args:
        html: Raw HTML content

    Returns:
        Extracted plain text

    Example:
        >>> html = '<html><body><p>Text here</p></body></html>'
        >>> extract_wiki_text_from_html(html)
        'Text here'
    """
    try:
        from bs4 import BeautifulSoup
        return _extract_with_beautifulsoup(html)
    except ImportError:
        logger.warning("BeautifulSoup not installed — using basic regex extraction")
        logger.info("For better quality: pip install beautifulsoup4")
        return _extract_with_regex(html)


def _extract_with_beautifulsoup(html: str) -> str:
    """Extract text using BeautifulSoup.

    Args:
        html: Raw HTML

    Returns:
        Extracted text
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content blocks
    for tag in soup.select(
        "script, style, header, footer, nav, aside, "
        "table.infobox, .navbox, .sidebar, .toc"
    ):
        tag.decompose()

    # Extract paragraphs and headers
    pieces = []
    for tag in soup.select("h1, h2, h3, h4, p, li"):
        text = tag.get_text(" ", strip=True)
        if text and len(text) > 10:  # Filter very short fragments
            pieces.append(text)

    result = "\n\n".join(pieces)
    logger.debug("Extracted %d characters from HTML", len(result))
    return result


def _extract_with_regex(html: str) -> str:
    """Extract text using regex (fallback method).

    Args:
        html: Raw HTML

    Returns:
        Extracted text
    """
    # Remove scripts and styles
    text = re.sub(
        r'<script[^>]*>.*?</script>',
        '',
        html,
        flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(
        r'<style[^>]*>.*?</style>',
        '',
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # Remove all HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Clean up whitespace
    text = re.sub(r'\s+', ' ', text)

    result = text.strip()
    logger.debug("Extracted %d characters from HTML (regex)", len(result))
    return result


def extract_title_from_html(html: str) -> str:
    """Extract title from HTML.

    Args:
        html: Raw HTML

    Returns:
        Page title or empty string
    """
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")

        # Try <title> tag
        title_tag = soup.find("title")
        if title_tag:
            return title_tag.get_text(strip=True)

        # Try first <h1>
        h1_tag = soup.find("h1")
        if h1_tag:
            return h1_tag.get_text(strip=True)

        return ""
    except ImportError:
        # Regex fallback
        match = re.search(r'<title[^>]*>(.*?)</title>', html, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()

        match = re.search(r'<h1[^>]*>(.*?)</h1>', html, re.IGNORECASE | re.DOTALL)
        if match:
            return re.sub(r'<[^>]+>', '', match.group(1)).strip()

        return ""


def extract_links_from_html(html: str) -> List[str]:
    """Extract all links from HTML.

    Args:
        html: Raw HTML

    Returns:
        List of URLs
    """
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")

        links = []
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            if href and not href.startswith("#"):
                links.append(href)

        return links
    except ImportError:
        # Regex fallback
        pattern = r'<a[^>]+href=["\']([^"\']+)["\']'
        matches = re.findall(pattern, html, re.IGNORECASE)
        return [m for m in matches if not m.startswith("#")]
