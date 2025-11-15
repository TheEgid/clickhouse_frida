"""Hashing utilities for generating document IDs."""

import hashlib
from functools import lru_cache
import logging

from llama_index.core import Document

logger = logging.getLogger(__name__)

MAX_TEXT_LENGTH_FOR_HASH = 2000


@lru_cache(maxsize=10000)
def hash_string(s: str) -> str:
    """Cached hash computation for frequently used strings.

    Args:
        s: String to hash

    Returns:
        MD5 hex digest
    """
    return hashlib.md5(s.encode()).hexdigest()


def generate_stable_doc_id(doc: Document) -> str:
    """Create a stable id using url/file_path or content hash.

    Priority order:
    1. URL (most stable)
    2. File path
    3. Content hash (fallback)

    Args:
        doc: Document to generate ID for

    Returns:
        Stable document ID string

    Example:
        >>> doc = Document(text="test", metadata={"url": "http://example.com"})
        >>> generate_stable_doc_id(doc)
        'doc_url_abc123...'
    """
    url = doc.metadata.get("url")
    if url:
        return f"doc_url_{hash_string(str(url))}"

    file_path = doc.metadata.get("file_path")
    if file_path:
        return f"doc_file_{hash_string(str(file_path))}"

    # Fallback to content hash
    content = (doc.text or "")[:MAX_TEXT_LENGTH_FOR_HASH]
    if not content:
        logger.warning("Document has no text content for ID generation")
        content = str(doc.metadata)

    return f"doc_content_{hash_string(content)}"
