"""CLI commands implementation."""

import sys
from pathlib import Path
from typing import Optional
import logging

from src.cli.logging_config import get_logger
from src.db.clickhouse_client import get_clickhouse_client, create_table
from src.db.vector_store import ClickHouseVectorStore
from src.db.helpers import validate_table_name
from src.ingestion.loader import load_documents_from_folder, load_wiki_articles
from src.ingestion.assembler import assemble_documents_from_chunks
from src.embedding.model import FridaEmbedding
from src.export.to_json import export_to_json
from llama_index.core import Settings, Document
from llama_index.core.schema import TextNode

logger = get_logger(__name__)


class Commands:
    """CLI commands handler."""

    def __init__(self, config: dict):
        """Initialize commands with configuration.

        Args:
            config: Configuration dictionary with DB connection params
        """
        self.config = config

    def init_table(self, table_name: str) -> bool:
        """Initialize empty table.

        Args:
            table_name: Name of table to create

        Returns:
            True if successful
        """
        try:
            with get_clickhouse_client(**self.config) as client:
                create_table(client, table_name)
                logger.info("✓ Table '%s' created successfully", table_name)
                return True
        except Exception as e:
            logger.error("Failed to create table: %s", e)
            return False

    def index_documents(
        self,
        source: str,
        table_name: str,
        source_type: str = "folder",
        batch_size: int = 64,
        force_recreate: bool = False,
        lemmatize: bool = False,
        parallel: bool = True,
    ) -> bool:
        """Index documents from source.

        Args:
            source: Source folder path
            table_name: Target table name
            source_type: Type of source ('folder' or 'wiki')
            batch_size: Batch size for processing
            force_recreate: Drop and recreate table
            lemmatize: Apply lemmatization
            parallel: Use parallel embedding processing

        Returns:
            True if successful
        """
        from src.ingestion.loader import initialize_and_index

        try:
            logger.info("="*60)
            logger.info("INDEXING CONFIGURATION")
            logger.info("="*60)
            logger.info("Source: %s", source)
            logger.info("Source type: %s", source_type)
            logger.info("Table: %s", table_name)
            logger.info("Batch size: %d", batch_size)
            logger.info("="*60)

            store, nodes = initialize_and_index(
                source=source,
                source_type=source_type,
                table_name=table_name,
                batch_size=batch_size,
                force_recreate=force_recreate,
                lemmatize_for_index=lemmatize,
                parallel_embedding=parallel,
                **self.config
            )

            if store and nodes:
                self._print_stats(store, nodes)
                logger.info("✅ Indexing completed successfully")
                return True
            else:
                logger.error("❌ Indexing failed")
                return False

        except Exception as e:
            logger.exception("Indexing error: %s", e)
            return False

    def search_interactive(self, table_name: str, limit: int = 5) -> bool:
        """Start interactive search mode.

        Args:
            table_name: Table to search in
            limit: Default number of results

        Returns:
            True if successful
        """
        try:
            with get_clickhouse_client(**self.config) as client:
                from src.db.helpers import table_exists

                if not table_exists(client, table_name):
                    logger.error("Table '%s' does not exist", table_name)
                    return False

                store = ClickHouseVectorStore(client, table_name)
                embed_model = FridaEmbedding()
                Settings.embed_model = embed_model

                logger.info("="*60)
                logger.info("🔍 INTERACTIVE SEARCH MODE")
                logger.info("="*60)
                logger.info("Commands:")
                logger.info("  • 'quit' or 'exit' - exit search mode")
                logger.info("  • 'limit N' - set result limit")
                logger.info("="*60)

                current_limit = limit

                while True:
                    try:
                        query = input("\n🔎 Query: ").strip()

                        if not query:
                            continue

                        if query.lower() in ('quit', 'exit', 'q'):
                            logger.info("👋 Goodbye!")
                            break

                        if query.lower().startswith('limit '):
                            try:
                                current_limit = int(query.split()[1])
                                logger.info("✓ Result limit set to %d", current_limit)
                                continue
                            except (ValueError, IndexError):
                                logger.error("Invalid limit format. Use: limit N")
                                continue

                        # Search
                        query_emb = embed_model.get_embedding(query)
                        results = store.search_by_cosine(query_emb, limit=current_limit)

                        self._print_search_results(results)

                    except KeyboardInterrupt:
                        logger.info("\n👋 Goodbye!")
                        break
                    except Exception as e:
                        logger.error("Search error: %s", e)

                return True

        except Exception as e:
            logger.exception("Interactive search error: %s", e)
            return False

    def search_once(self, table_name: str, query: str, limit: int = 5) -> bool:
        """Execute single search query.

        Args:
            table_name: Table to search in
            query: Search query
            limit: Number of results

        Returns:
            True if successful
        """
        try:
            with get_clickhouse_client(**self.config) as client:
                from src.db.helpers import table_exists

                if not table_exists(client, table_name):
                    logger.error("Table '%s' does not exist", table_name)
                    return False

                store = ClickHouseVectorStore(client, table_name)
                embed_model = FridaEmbedding()

                logger.info("🔎 Searching: %s", query)
                query_emb = embed_model.get_embedding(query)
                results = store.search_by_cosine(query_emb, limit=limit)

                self._print_search_results(results)
                return True

        except Exception as e:
            logger.exception("Search error: %s", e)
            return False

    def show_stats(self, table_name: str) -> bool:
        """Show database statistics.

        Args:
            table_name: Table name

        Returns:
            True if successful
        """
        try:
            with get_clickhouse_client(**self.config) as client:
                from src.db.helpers import table_exists, load_existing_data

                if not table_exists(client, table_name):
                    self._print_table_not_found(client, table_name)
                    return False

                store, nodes = load_existing_data(client, table_name)

                if store and nodes:
                    self._print_stats(store, nodes)
                    return True
                else:
                    logger.error("Failed to load data from '%s'", table_name)
                    return False

        except Exception as e:
            logger.exception("Stats error: %s", e)
            return False

    def export(self, table_name: str, output_file: str) -> bool:
        """Export data to JSON.

        Args:
            table_name: Source table
            output_file: Output JSON file path

        Returns:
            True if successful
        """
        try:
            with get_clickhouse_client(**self.config) as client:
                from src.db.helpers import load_existing_data

                store, nodes = load_existing_data(client, table_name)

                if not store or not nodes:
                    logger.error("No data to export from '%s'", table_name)
                    return False

                export_to_json(store, nodes, output_file)
                logger.info("✓ Exported to %s", output_file)
                return True

        except Exception as e:
            logger.exception("Export error: %s", e)
            return False

    def clear_table(self, table_name: str, confirm: bool = False) -> bool:
        """Clear table data.

        Args:
            table_name: Table to clear
            confirm: Skip confirmation prompt

        Returns:
            True if successful
        """
        try:
            with get_clickhouse_client(**self.config) as client:
                from src.db.helpers import table_exists

                if not table_exists(client, table_name):
                    logger.info("Table '%s' does not exist", table_name)
                    return True

                if not confirm:
                    count = client.command(
                        f"SELECT count() FROM {validate_table_name(table_name)}"
                    )
                    logger.warning(
                        "⚠️  WARNING: This will delete %d documents from '%s'",
                        count, table_name
                    )
                    response = input("Type 'yes' to confirm: ").strip().lower()
                    if response != 'yes':
                        logger.info("❌ Cancelled")
                        return False

                client.command(f"DROP TABLE IF EXISTS {validate_table_name(table_name)}")
                logger.info("✓ Table '%s' cleared", table_name)
                return True

        except Exception as e:
            logger.exception("Clear error: %s", e)
            return False

    def benchmark(self, table_name: str, num_queries: int = 10) -> bool:
        """Run search benchmarks.

        Args:
            table_name: Table to benchmark
            num_queries: Number of test queries

        Returns:
            True if successful
        """
        import time

        try:
            with get_clickhouse_client(**self.config) as client:
                from src.db.helpers import table_exists

                if not table_exists(client, table_name):
                    logger.error("Table '%s' does not exist", table_name)
                    return False

                store = ClickHouseVectorStore(client, table_name)
                embed_model = FridaEmbedding()

                test_queries = [
                    "What is machine learning?",
                    "How does neural network work?",
                    "Explain vector embeddings",
                    "Database optimization techniques",
                    "Python programming best practices",
                    "Data science fundamentals",
                    "Cloud computing architecture",
                    "Artificial intelligence applications",
                    "Web development frameworks",
                    "Cybersecurity basics"
                ]

                queries = test_queries[:num_queries]

                logger.info("="*60)
                logger.info("⚡ RUNNING BENCHMARK (%d queries)", num_queries)
                logger.info("="*60)

                # Warmup
                warmup_emb = embed_model.get_embedding(queries[0])
                store.search_by_cosine(warmup_emb, limit=5)

                # Benchmark
                total_time = 0
                embedding_time = 0
                search_time = 0

                for query in queries:
                    t0 = time.time()
                    query_emb = embed_model.get_embedding(query)
                    t1 = time.time()
                    embedding_time += (t1 - t0)

                    t2 = time.time()
                    results = store.search_by_cosine(query_emb, limit=10)
                    t3 = time.time()
                    search_time += (t3 - t2)

                    total_time += (t3 - t0)

                avg_total = total_time / num_queries
                avg_embedding = embedding_time / num_queries
                avg_search = search_time / num_queries

                logger.info("📈 Results:")
                logger.info("  • Average total time: %.2f ms", avg_total*1000)
                logger.info("  • Average embedding time: %.2f ms", avg_embedding*1000)
                logger.info("  • Average search time: %.2f ms", avg_search*1000)
                logger.info("  • Queries per second: %.2f", 1/avg_total)
                logger.info("="*60)

                return True

        except Exception as e:
            logger.exception("Benchmark error: %s", e)
            return False

    # Helper methods

    def _print_stats(self, store: ClickHouseVectorStore, nodes: list) -> None:
        """Print statistics about loaded data."""
        print("\n" + "="*60)
        print("📊 DATABASE STATISTICS")
        print("="*60)
        print(f"Total documents in DB: {store.count()}")
        print(f"Loaded nodes: {len(nodes)}")

        if nodes:
            # Analyze metadata
            sources = {}
            for node in nodes:
                source = node.metadata.get("source", "unknown")
                sources[source] = sources.get(source, 0) + 1

            print("\n📁 Documents by source:")
            for source, count in sorted(sources.items()):
                print(f"  • {source}: {count}")

            # Embedding stats
            from src.embedding.util import is_finite_vector

            if nodes[0].embedding:
                emb_dim = len(nodes[0].embedding)
                print(f"\n🔢 Embedding dimension: {emb_dim}")

                valid_embeddings = sum(
                    1 for n in nodes[:100]
                    if is_finite_vector(n.embedding or [])
                )
                print(f"✓ Valid embeddings (sample): {valid_embeddings}/100")

        print("="*60 + "\n")

    def _print_search_results(self, results: list) -> None:
        """Print search results."""
        import json

        if not results:
            print("❌ No results found")
            return

        print(f"\n✨ Found {len(results)} results:\n")

        for i, result in enumerate(results, 1):
            dist = result.get('dist', 0)
            text = result.get('text', '')[:200]
            metadata = result.get('metadata', '{}')

            try:
                meta_dict = json.loads(metadata) if isinstance(metadata, str) else metadata
                source = meta_dict.get('source', 'unknown')
                file_name = meta_dict.get('file_name', meta_dict.get('url', 'N/A'))
            except:
                source = 'unknown'
                file_name = 'N/A'

            print(f"{i}. [Distance: {dist:.4f}] ({source})")
            print(f"   File: {file_name}")
            print(f"   Text: {text}...")
            print()

    def _print_table_not_found(self, client, table_name: str) -> None:
        """Print helpful message when table not found."""
        print("\n" + "="*60)
        print(f"📋 Table '{table_name}' not found")
        print("="*60)
        print("\nThe table has not been created yet.")
        print("\nTo get started:")
        print("\n1. Index documents:")
        print("   python -m src.main index --source <folder>\n")
        print("2. Or initialize empty table:")
        print("   python -m src.main init\n")

        try:
            result = client.query("SHOW TABLES")
            tables = [row[0] for row in result.result_rows]

            if tables:
                print("Available tables in database:")
                for table in tables:
                    try:
                        count = client.command(f"SELECT count() FROM {table}")
                        print(f"  • {table} ({count} documents)")
                    except:
                        print(f"  • {table}")
            else:
                print("(no tables found in database)")
        except Exception as e:
            logger.debug("Failed to list tables: %s", e)

        print("="*60)
