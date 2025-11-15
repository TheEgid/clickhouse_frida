"""ClickHouse vector store implementation."""

from typing import Any, Dict, List, Optional, Tuple
import logging
import json

import clickhouse_connect

from src.db.helpers import validate_table_name
from src.embedding.util import normalize_vector

logger = logging.getLogger(__name__)


class ClickHouseVectorStore:
    """Light wrapper for ClickHouse vector retrieval and metadata operations."""

    def __init__(
        self,
        client: clickhouse_connect.driver.Client,
        table_name: str,
        normalize_vectors: bool = True,
    ) -> None:
        """Initialize vector store.

        Args:
            client: ClickHouse client instance
            table_name: Name of table to use
            normalize_vectors: Whether to normalize query vectors
        """
        self.client = client
        self.table_name = validate_table_name(table_name)
        self.normalize_vectors = normalize_vectors
        # llama_index expects attribute
        self.stores_text = True
        self._count_cache: Optional[Tuple[int, float]] = None  # (count, timestamp)

    def count(self, use_cache: bool = True, cache_ttl: float = 60.0) -> int:
        """Get document count with optional caching.

        Args:
            use_cache: Whether to use cached count
            cache_ttl: Cache TTL in seconds

        Returns:
            Number of documents in table
        """
        import time

        if use_cache and self._count_cache:
            cached_count, cached_time = self._count_cache
            if time.time() - cached_time < cache_ttl:
                return cached_count

        try:
            q = f"SELECT count() FROM {self.table_name}"
            count = int(self.client.command(q))
            self._count_cache = (count, time.time())
            return count
        except Exception as e:
            logger.error("Failed to get count from %s: %s", self.table_name, e)
            return 0

    def search_by_cosine(
        self,
        query_embedding: List[float],
        limit: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search by cosine distance with optional metadata filtering.

        Args:
            query_embedding: Query vector
            limit: Maximum number of results
            filter_metadata: Optional metadata filters (key-value pairs)

        Returns:
            List of search results with keys: id, text, metadata, dist
        """
        if self.normalize_vectors:
            query_embedding = normalize_vector(query_embedding)

        # Build WHERE clause for metadata filtering
        where_clause = ""
        if filter_metadata:
            conditions = []
            for key, value in filter_metadata.items():
                # Safe JSON extraction using JSONExtractString
                conditions.append(
                    f"JSONExtractString(metadata, '{key}') = '{value}'"
                )
            if conditions:
                where_clause = "WHERE " + " AND ".join(conditions)

        q = f"""
        SELECT
            id,
            text,
            metadata,
            cosineDistance(embedding, %(q_emb)s) AS dist
        FROM {self.table_name}
        {where_clause}
        ORDER BY dist
        LIMIT %(limit)s
        """

        try:
            res = self.client.query(q, {"q_emb": query_embedding, "limit": limit})
            # Compatible with Python < 3.10 (no strict parameter)
            return [
                dict(zip(res.column_names, row))
                for row in res.result_rows
            ]
        except Exception as e:
            logger.error("Vector search failed in %s: %s", self.table_name, e)
            return []

    def delete_by_ids(self, doc_ids: List[str]) -> int:
        """Delete documents by IDs.

        Args:
            doc_ids: List of document IDs to delete

        Returns:
            Number of deleted documents
        """
        if not doc_ids:
            return 0

        try:
            # Use ALTER TABLE DELETE for efficient deletion
            ids_str = ", ".join(f"'{doc_id}'" for doc_id in doc_ids)
            q = f"ALTER TABLE {self.table_name} DELETE WHERE id IN ({ids_str})"
            self.client.command(q)

            # Clear cache
            self._count_cache = None

            logger.info("Deleted %d documents from %s", len(doc_ids), self.table_name)
            return len(doc_ids)
        except Exception as e:
            logger.error("Failed to delete documents: %s", e)
            return 0

    def get_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get document by ID.

        Args:
            doc_id: Document ID

        Returns:
            Document dict or None if not found
        """
        try:
            q = f"""
            SELECT id, text, metadata, embedding
            FROM {self.table_name}
            WHERE id = %(doc_id)s
            LIMIT 1
            """
            res = self.client.query(q, {"doc_id": doc_id})

            if res.result_rows:
                row = res.result_rows[0]
                return dict(zip(res.column_names, row))
            return None
        except Exception as e:
            logger.error("Failed to get document %s: %s", doc_id, e)
            return None
