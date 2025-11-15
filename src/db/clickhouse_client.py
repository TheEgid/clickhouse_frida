"""ClickHouse client connection and table management."""

from contextlib import contextmanager
from typing import Generator, Optional
import logging

import clickhouse_connect

from src.db.helpers import validate_table_name

logger = logging.getLogger(__name__)


@contextmanager
def get_clickhouse_client(
    host: str = "192.168.1.77",
    port: int = 9000,
    username: str = "default",
    password: str = "",
    database: str = "default",
    connect_timeout: int = 10,
    send_receive_timeout: int = 30,
) -> Generator[clickhouse_connect.driver.Client, None, None]:
    """Create and sanity-check clickhouse-connect client with context manager.

    Usage:
        with get_clickhouse_client() as client:
            client.query(...)

    Args:
        host: ClickHouse server host
        port: ClickHouse server port
        username: Database username
        password: Database password
        database: Database name
        connect_timeout: Connection timeout in seconds
        send_receive_timeout: Query timeout in seconds

    Yields:
        ClickHouse client instance

    Raises:
        Exception: If connection fails
    """
    client = None
    try:
        client = clickhouse_connect.get_client(
            host=host,
            port=port,
            username=username,
            password=password,
            database=database,
            connect_timeout=connect_timeout,
            send_receive_timeout=send_receive_timeout,
        )
        # Verify connection
        client.command("SELECT 1")
        logger.debug("Connected to ClickHouse %s:%s (database: %s)", host, port, database)
        yield client
    except Exception as e:
        logger.error("Failed to connect to ClickHouse: %s", e)
        raise
    finally:
        if client:
            try:
                client.close()
            except Exception as e:
                logger.debug("Error closing client: %s", e)


def create_table(
    client: clickhouse_connect.driver.Client,
    table_name: str = "novaya",
    vector_dimension: Optional[int] = None,
    create_index: bool = True,
) -> None:
    """Create table with optimized schema and optional vector index.

    Args:
        client: ClickHouse client
        table_name: Name of table to create
        vector_dimension: Optional dimension constraint for embeddings
        create_index: Whether to create additional indexes

    Raises:
        ValueError: If table name is invalid
    """
    table_name = validate_table_name(table_name)

    # Build dimension constraint if specified
    dimension_constraint = ""
    if vector_dimension:
        dimension_constraint = (
            f"CONSTRAINT check_embedding_dim CHECK length(embedding) = {vector_dimension}"
        )

    sql = f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        id String,
        text String,
        embedding Array(Float32) {dimension_constraint},
        metadata String,
        created_at DateTime DEFAULT now()
    ) ENGINE = MergeTree()
    ORDER BY (id, created_at)
    SETTINGS index_granularity = 8192
    """

    client.command(sql)
    logger.info("Table '%s' created/verified", table_name)

    # Create additional indexes for better query performance
    if create_index:
        try:
            # Index on metadata fields (if using JSON queries frequently)
            client.command(
                f"ALTER TABLE {table_name} "
                f"ADD INDEX IF NOT EXISTS idx_metadata metadata "
                f"TYPE ngrambf_v1(4, 512, 2, 0) GRANULARITY 1"
            )
            logger.debug("Created metadata index for table '%s'", table_name)
        except Exception as e:
            logger.debug("Index creation skipped or failed: %s", e)
