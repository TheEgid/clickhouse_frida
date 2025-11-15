"""Ingestion package - document loading and processing."""

from src.ingestion.loader import (
    load_documents_from_folder,
    load_wiki_articles,
    initialize_and_index,
)
from src.ingestion.assembler import assemble_documents_from_chunks
from src.ingestion.batcher import batch

__all__ = [
    "load_documents_from_folder",
    "load_wiki_articles",
    "initialize_and_index",
    "assemble_documents_from_chunks",
    "batch",
]
