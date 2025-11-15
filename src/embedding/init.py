"""Embedding package - vector embeddings generation."""

from src.embedding.model import FridaEmbedding, get_embeddings_for_texts
from src.embedding.util import is_finite_vector, normalize_vector

__all__ = [
    "FridaEmbedding",
    "get_embeddings_for_texts",
    "is_finite_vector",
    "normalize_vector",
]
