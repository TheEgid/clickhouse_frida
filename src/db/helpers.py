"""Database helper functions."""

import re
import json
import logging
from typing import Set, Optional, List, Tuple

import clickhouse_connect
from llama_index.core.schema import TextNode

from src.db.vector_store import ClickHouseVectorStore

logger = logging.getLogger(__name__)

VALID_TABLE_RE = re.compile(r"^[A-Za-z0-9_]+$")


def validate_table_name(name: str) -> str:
    """Ensure table name is safe (prevents SQL injection).

    Args:
        name: Table name to validate

    Returns:
        Validated table name

    Raises:
        ValueError: If table name is invalid
    """
    if not VALID_TABLE_RE.match(name):
        raise ValueError(
            f"Invalid table name '{name}'. "
            "Only letters, digits and underscores allowed"
        )
    return name


def table_exists(client: clickhouse_connect.driver.Client, table_name: str) -> bool:
    """Check if table exists.

    Args:
        client: ClickHouse client
        table_name: Name of table to check

    Returns:
        True if table exists
    """
    try:
        client.command(f"SELECT 1 FROM {validate_table_name(table_name)} LIMIT 0")
        return True
    except Exception:
        return False


def get_existing_doc_ids(
    client: clickhouse_connect.driver.Client,
    table_name: str = "novaya",
) -> Set[str]:
    """Get existing document IDs efficiently using set.

    Args:
        client: ClickHouse client
        table_name: Name of table

    Returns:
        Set of existing document IDs
    """
    table_name = validate_table_name(table_name)

    # Check if table exists
    if not table_exists(client, table_name):
        logger.info("Table '%s' does not exist", table_name)
        return set()

    try:
        # Use DISTINCT for deduplication at database level
        res = client.query(f"SELECT DISTINCT id FROM {table_name}")
        return {str(r[0]) for r in res.result_rows if r and r[0]}
    except Exception as e:
        logger.error("Failed to read existing ids: %s", e)
        return set()


def load_existing_data(
    client: clickhouse_connect.driver.Client,
    table_name: str = "novaya",
    limit: Optional[int] = None,
) -> Tuple[Optional[ClickHouseVectorStore], Optional[List[TextNode]]]:
    """Load existing data from ClickHouse with optional limit.

    Args:
        client: ClickHouse client
        table_name: Name of table
        limit: Optional limit on number of documents to load

    Returns:
        Tuple of (vector_store, nodes) or (None, None) on failure
    """
    table_name = validate_table_name(table_name)

    # Check table exists
    if not table_exists(client, table_name):
        logger.info("Table '%s' not found", table_name)
        return None, None

    try:
        # Build query with optional limit
        limit_clause = f"LIMIT {limit}" if limit else ""
        query = f"""
        SELECT id, text, embedding, metadata
        FROM {table_name}
        ORDER BY created_at DESC
        {limit_clause}
        """

        res = client.query(query)
        nodes: List[TextNode] = []

        for row in res.result_rows:
            doc_id, text, embedding, metadata_str = row

            # Parse metadata
            metadata = {}
            if isinstance(metadata_str, str):
                try:
                    metadata = json.loads(metadata_str)
                except json.JSONDecodeError as e:
                    logger.warning("Failed to parse metadata for %s: %s", doc_id, e)

            node_id = metadata.get("doc_id") or doc_id
            nodes.append(TextNode(
                text=text,
                metadata=metadata or {},
                embedding=embedding or [],
                id_=node_id
            ))

        store = ClickHouseVectorStore(client, table_name)
        logger.info("Loaded %d nodes from %s", len(nodes), table_name)
        return store, nodes

    except Exception as e:
        logger.exception("Failed to load data from %s: %s", table_name, e)
        return None, None
