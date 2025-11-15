"""JSON export functionality."""

import json
import logging
from typing import List
from pathlib import Path

from llama_index.core.schema import TextNode
from src.db.vector_store import ClickHouseVectorStore

logger = logging.getLogger(__name__)


def export_to_json(
    store: ClickHouseVectorStore,
    nodes: List[TextNode],
    output_file: str = "export.json",
    include_embeddings: bool = False,
    pretty: bool = True,
) -> None:
    """Export data to JSON file.

    Args:
        store: Vector store instance
        nodes: List of nodes to export
        output_file: Output file path
        include_embeddings: Whether to include embedding vectors
        pretty: Whether to format JSON with indentation

    Raises:
        IOError: If file cannot be written
    """
    logger.info("Exporting %d documents to %s...", len(nodes), output_file)

    data = []
    for node in nodes:
        item = {
            "id": node.id_,
            "text": node.text,
            "metadata": node.metadata,
        }

        if include_embeddings:
            item["embedding"] = node.embedding
            item["embedding_dim"] = len(node.embedding) if node.embedding else 0
        else:
            item["embedding_dim"] = len(node.embedding) if node.embedding else 0

        data.append(item)

    # Ensure output directory exists
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        if pretty:
            json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            json.dump(data, f, ensure_ascii=False, separators=(',', ':'))

    file_size = output_path.stat().st_size
    logger.info(
        "✓ Exported %d documents to %s (%.2f MB)",
        len(data), output_file, file_size / 1024 / 1024
    )


def export_to_csv(
    nodes: List[TextNode],
    output_file: str = "export.csv",
    include_text: bool = True,
    text_max_length: int = 500,
) -> None:
    """Export data to CSV file.

    Args:
        nodes: List of nodes to export
        output_file: Output file path
        include_text: Whether to include full text
        text_max_length: Maximum text length in CSV
    """
    import csv

    logger.info("Exporting %d documents to CSV...", len(nodes))

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['id', 'source', 'embedding_dim']
        if include_text:
            fieldnames.append('text')

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for node in nodes:
            row = {
                'id': node.id_,
                'source': node.metadata.get('source', 'unknown'),
                'embedding_dim': len(node.embedding) if node.embedding else 0,
            }

            if include_text:
                text = node.text or ""
                if len(text) > text_max_length:
                    text = text[:text_max_length] + "..."
                row['text'] = text

            writer.writerow(row)

    logger.info("✓ Exported to %s", output_file)


def export_metadata_stats(
    nodes: List[TextNode],
    output_file: str = "metadata_stats.json",
) -> None:
    """Export metadata statistics.

    Args:
        nodes: List of nodes to analyze
        output_file: Output file path
    """
    from collections import Counter

    logger.info("Analyzing metadata for %d documents...", len(nodes))

    stats = {
        "total_documents": len(nodes),
        "sources": Counter(),
        "file_types": Counter(),
        "embedding_dimensions": Counter(),
    }

    for node in nodes:
        # Count sources
        source = node.metadata.get("source", "unknown")
        stats["sources"][source] += 1

        # Count file types
        file_type = node.metadata.get("file_type", "unknown")
        stats["file_types"][file_type] += 1

        # Count embedding dimensions
        emb_dim = len(node.embedding) if node.embedding else 0
        stats["embedding_dimensions"][str(emb_dim)] += 1

    # Convert Counters to dicts for JSON serialization
    stats["sources"] = dict(stats["sources"])
    stats["file_types"] = dict(stats["file_types"])
    stats["embedding_dimensions"] = dict(stats["embedding_dimensions"])

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    logger.info("✓ Exported metadata stats to %s", output_file)
