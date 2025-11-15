"""ClickHouse Vector Store - Main package."""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "High-performance vector store for LlamaIndex with ClickHouse backend"

from src.db.vector_store import ClickHouseVectorStore
from src.db.clickhouse_client import get_clickhouse_client, create_table
from src.embedding.model import FridaEmbedding

__all__ = [
    "ClickHouseVectorStore",
    "get_clickhouse_client",
    "create_table",
    "FridaEmbedding",
]
