"""Embedding model wrapper and utilities."""

from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

# Import your actual embedding model
from others.frida import FridaEmbedding as BaseFridaEmbedding

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_WORKERS = 4


class FridaEmbedding(BaseFridaEmbedding):
    """Wrapper around FridaEmbedding with additional utilities."""

    def __init__(self, *args, **kwargs):
        """Initialize embedding model."""
        super().__init__(*args, **kwargs)


def get_embeddings_for_texts(
    embed_model: FridaEmbedding,
    texts: List[str],
    parallel: bool = True,
    max_workers: int = DEFAULT_EMBEDDING_WORKERS,
) -> List[List[float]]:
    """Get embeddings with batch API and parallel processing fallback.

    Priority:
    1. Batch API (get_embeddings)
    2. Parallel single calls
    3. Sequential fallback

    Args:
        embed_model: Embedding model instance
        texts: List of texts to embed
        parallel: Whether to use parallel processing
        max_workers: Maximum number of worker threads

    Returns:
        List of embedding vectors
    """
    if not texts:
        return []

    # Try batch API first
    if hasattr(embed_model, "get_embeddings"):
        try:
            return embed_model.get_embeddings(texts)
        except Exception as e:
            logger.warning("Batch embedding failed, using fallback: %s", e)

    if hasattr(embed_model, "get_batch_embeddings"):
        try:
            return embed_model.get_batch_embeddings(texts)
        except Exception as e:
            logger.warning("Batch embedding failed, using fallback: %s", e)

    # Parallel fallback for speed
    if parallel and len(texts) > 1:
        from typing import Optional, Tuple

        embeddings: List[Optional[List[float]]] = [None] * len(texts)

        def _embed_single(idx: int, text: str) -> Tuple[int, List[float]]:
            if hasattr(embed_model, "get_embedding"):
                return idx, embed_model.get_embedding(text)
            return idx, getattr(embed_model, "_get_text_embedding")(text)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_embed_single, idx, text): idx
                for idx, text in enumerate(texts)
            }

            for future in as_completed(futures):
                try:
                    idx, emb = future.result()
                    embeddings[idx] = emb
                except Exception as e:
                    idx = futures[future]
                    logger.error("Failed to embed text at index %d: %s", idx, e)
                    embeddings[idx] = []

        return [emb if emb is not None else [] for emb in embeddings]

    # Sequential fallback
    embeddings_seq: List[List[float]] = []
    for text in texts:
        try:
            if hasattr(embed_model, "get_embedding"):
                embeddings_seq.append(embed_model.get_embedding(text))
            else:
                embeddings_seq.append(getattr(embed_model, "_get_text_embedding")(text))
        except Exception as e:
            logger.error("Failed to embed text: %s", e)
            embeddings_seq.append([])

    return embeddings_seq
