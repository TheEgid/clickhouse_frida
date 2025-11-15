"""Text processing utilities including lemmatization."""

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# Lazy initialization of heavy dependencies
_morph_analyzer: Optional[object] = None


def get_morph_analyzer():
    """Lazy initialization of morphological analyzer.

    Returns:
        pymorphy3.MorphAnalyzer instance

    Note:
        Only initializes on first call to avoid loading heavy resources
        when not needed.
    """
    global _morph_analyzer
    if _morph_analyzer is None:
        try:
            import pymorphy3
            _morph_analyzer = pymorphy3.MorphAnalyzer()
            logger.debug("Initialized pymorphy3 analyzer")
        except ImportError:
            logger.error("pymorphy3 not installed. Install with: pip install pymorphy3")
            raise
    return _morph_analyzer


def lemmatize_text(text: str, use_cache: bool = True) -> str:
    """Return simple lemma sequence.

    Keep separate from embedding pipeline (why: lemmatization
    can harm embedding semantic fidelity).

    Args:
        text: Text to lemmatize
        use_cache: Whether to use morphological analyzer cache

    Returns:
        Lemmatized text with words in normal form

    Example:
        >>> lemmatize_text("машинное обучение работает")
        "машинный обучение работать"
    """
    if not text or not text.strip():
        return ""

    try:
        morph = get_morph_analyzer()
        words = (w for w in text.split() if w.strip())
        lemmas = [morph.parse(w)[0].normal_form for w in words]
        return " ".join(lemmas)
    except Exception as e:
        logger.error("Lemmatization failed: %s", e)
        # Fallback to original text
        return text


def clean_text(text: str, remove_extra_whitespace: bool = True) -> str:
    """Clean and normalize text.

    Args:
        text: Text to clean
        remove_extra_whitespace: Remove extra spaces and newlines

    Returns:
        Cleaned text
    """
    if not text:
        return ""

    if remove_extra_whitespace:
        import re
        # Replace multiple whitespace with single space
        text = re.sub(r'\s+', ' ', text)

    return text.strip()


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to maximum length.

    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add if truncated

    Returns:
        Truncated text
    """
    if not text or len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)] + suffix


def extract_sentences(text: str, max_sentences: int = 3) -> List[str]:
    """Extract first N sentences from text.

    Args:
        text: Source text
        max_sentences: Maximum number of sentences

    Returns:
        List of sentences
    """
    import re

    # Simple sentence splitter (can be improved)
    sentences = re.split(r'[.!?]+\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    return sentences[:max_sentences]
