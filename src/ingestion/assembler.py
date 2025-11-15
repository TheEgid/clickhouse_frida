"""Document assembling from chunks."""

from typing import Dict, List
import logging

from llama_index.core import Document

logger = logging.getLogger(__name__)


def assemble_documents_from_chunks(documents: List[Document]) -> List[Document]:
    """Combine chunked documents by numeric chunk_index.

    Preserve metadata from first chunk.

    Args:
        documents: List of potentially chunked documents

    Returns:
        List of assembled documents
    """
    chunks_by_url: Dict[str, List[Document]] = {}
    standalone: List[Document] = []

    # Single pass grouping
    for doc in documents:
        url = doc.metadata.get("url")
        if url:
            chunks_by_url.setdefault(url, []).append(doc)
        else:
            standalone.append(doc)

    assembled: List[Document] = []

    for url, chunks in chunks_by_url.items():
        if not chunks:
            continue

        # Sort by chunk_index
        def _key(d: Document) -> int:
            try:
                return int(d.metadata.get("chunk_index", 0))
            except (ValueError, TypeError):
                return 0

        sorted_chunks = sorted(chunks, key=_key)

        # Efficient string concatenation using join
        combined = "\n\n".join(c.text for c in sorted_chunks if c.text)

        # Preserve all metadata from first chunk
        meta = sorted_chunks[0].metadata.copy()
        meta.update({
            "chunks_count": len(sorted_chunks),
            "assembled_from_chunks": True,
            "url": url,
            "chunk_indices": [c.metadata.get("chunk_index") for c in sorted_chunks]
        })

        assembled.append(Document(text=combined, metadata=meta))

    result = assembled + standalone
    logger.debug(
        "Assembled %d documents (%d from chunks, %d standalone)",
        len(result), len(assembled), len(standalone)
    )
    return result
