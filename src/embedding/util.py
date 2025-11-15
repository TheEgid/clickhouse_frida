"""Embedding utility functions."""

from typing import Iterable, List
import numpy as np
import logging

logger = logging.getLogger(__name__)


def is_finite_vector(vec: Iterable[float]) -> bool:
    """Check all values are finite numbers using numpy for speed.

    Args:
        vec: Vector to check

    Returns:
        True if all values are finite
    """
    try:
        arr = np.asarray(vec, dtype=np.float32)
        return bool(np.all(np.isfinite(arr)))
    except (ValueError, TypeError) as e:
        logger.debug("Vector validation failed: %s", e)
        return False


def normalize_vector(vec: List[float]) -> List[float]:
    """Normalize vector to unit length for cosine distance optimization.

    Args:
        vec: Vector to normalize

    Returns:
        Normalized vector
    """
    try:
        arr = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        if norm > 0:
            return (arr / norm).tolist()
        return vec
    except Exception as e:
        logger.warning("Normalization failed: %s", e)
        return vec
