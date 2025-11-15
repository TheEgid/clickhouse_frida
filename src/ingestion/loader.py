"""Document loading from various sources."""

from pathlib import Path
from typing import List, Tuple, Optional
import logging

from llama_index.core import Document, Settings
from llama_index.core.schema import TextNode

from src.db.clickhouse_client import get_clickhouse_client, create_table
from src.db.vector_store import ClickHouseVectorStore
from src.db.helpers import get_existing_doc_ids
from src.ingestion.assembler import assemble_documents_from_chunks
from src.embedding.model import FridaEmbedding
from src.utils.hashing import generate_stable_doc_id
from src.utils.html_parser import extract_wiki_text_from_html
from src.ingestion.batcher import batch
from src.embedding.util import is_finite_vector, normalize_vector

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 64
DEFAULT_EXTENSIONS = {".txt", ".md", ".json", ".html", ".htm"}


def load_documents_from_folder(folder: str) -> List[Document]:
    """Load documents from folder supporting multiple formats.

    Args:
        folder: Path to folder containing documents

    Returns:
        List of loaded documents
    """
    docs = []
    base = Path(folder)

    if not base.exists():
        logger.error("Documents folder not found: %s", folder)
        return []

    for p in base.glob("**/*"):
        if not p.is_file() or p.suffix.lower() not in DEFAULT_EXTENSIONS:
            continue

        try:
            text = p.read_text(encoding="utf-8", errors="ignore")

            if not text.strip() or len(text) < 10:
                logger.debug("Skipping empty/short file: %s", p)
                continue

            meta = {
                "file_path": str(p),
                "file_name": p.name,
                "file_type": p.suffix.lower(),
                "source": "folder",
            }

            docs.append(Document(text=text, metadata=meta))

        except Exception as e:
            logger.error("Failed reading file %s: %s", p, e)

    logger.info("Loaded %d documents from %s", len(docs), folder)
    return docs


def load_wiki_articles(folder: str) -> List[Document]:
    """Load Wikipedia-like exported HTML files and parse them into plain text Documents.

    Args:
        folder: Path to folder containing HTML files

    Returns:
        List of parsed documents
    """
    docs = []
    base = Path(folder)

    if not base.exists():
        logger.error("Wiki folder not found: %s", folder)
        return []

    html_files = list(base.glob("**/*.html")) + list(base.glob("**/*.htm"))

    for p in html_files:
        try:
            raw_html = p.read_text(encoding="utf-8", errors="ignore")
            parsed = extract_wiki_text_from_html(raw_html)

            if not parsed.strip() or len(parsed) < 50:
                logger.debug("Skipping empty/short wiki file: %s", p)
                continue

            meta = {
                "file_path": str(p),
                "file_name": p.name,
                "source": "wiki_html",
                "url": None,
            }

            docs.append(Document(text=parsed, metadata=meta))

        except Exception as e:
            logger.error("Failed parsing wiki file %s: %s", p, e)

    logger.info("Loaded %d wiki articles from %s", len(docs), folder)
    return docs


def insert_documents_to_clickhouse(
    documents: List[Document],
    client,
    table_name: str = "novaya",
    batch_size: int = DEFAULT_BATCH_SIZE,
    lemmatize_for_index: bool = False,
    normalize_vectors: bool = True,
    parallel_embedding: bool = True,
) -> Tuple[Optional[ClickHouseVectorStore], List[TextNode]]:
    """Insert documents in batches with embeddings.

    Args:
        documents: List of documents to insert
        client: ClickHouse client
        table_name: Target table name
        batch_size: Number of documents per batch
        lemmatize_for_index: Whether to lemmatize text before embedding
        normalize_vectors: Normalize embeddings to unit vectors
        parallel_embedding: Use parallel processing for embeddings

    Returns:
        Tuple of (vector_store, nodes) or (None, []) on failure
    """
    import json
    from src.utils.text_processing import lemmatize_text
    from src.embedding.model import get_embeddings_for_texts

    if not documents:
        logger.warning("No documents to insert")
        return None, []

    create_table(client, table_name)

    # Prepare embedding model
    embed_model = FridaEmbedding()
    Settings.embed_model = embed_model

    nodes: List[TextNode] = []
    total_inserted = 0

    # Filter and prepare documents
    prepared: List[Tuple[Document, str, str]] = []
    for doc in documents:
        text = (doc.text or "").strip()
        if not text:
            continue

        doc_id = getattr(doc, "doc_id", None) or generate_stable_doc_id(doc)
        meta = doc.metadata.copy()
        meta["doc_id"] = doc_id

        # Preprocess text
        processed = lemmatize_text(text) if lemmatize_for_index else text
        prepared.append((doc, doc_id, processed))

    if not prepared:
        logger.error("No valid documents after preprocessing")
        return None, []

    # Process in batches
    for batch_idx, batch_items in enumerate(batch(prepared, batch_size)):
        texts = [item[2] for item in batch_items]

        try:
            embeddings = get_embeddings_for_texts(
                embed_model,
                texts,
                parallel=parallel_embedding
            )
        except Exception as e:
            logger.error("Embedding batch %d failed: %s", batch_idx, e)
            continue

        # Prepare rows for bulk insert
        rows: List[Tuple[str, str, List[float], str]] = []
        batch_nodes: List[TextNode] = []

        for (doc, doc_id, processed), emb in zip(batch_items, embeddings):
            if not emb or not is_finite_vector(emb):
                logger.warning("Skipping doc %s due to invalid embedding", doc_id)
                continue

            # Normalize if requested
            if normalize_vectors:
                emb = normalize_vector(emb)

            metadata = doc.metadata.copy()
            metadata.setdefault("source", "unknown")
            metadata["doc_id"] = doc_id

            # Serialize metadata once
            metadata_json = json.dumps(
                metadata,
                ensure_ascii=False,
                separators=(',', ':')
            )

            rows.append((
                doc_id,
                processed,
                [float(x) for x in emb],
                metadata_json
            ))

            batch_nodes.append(TextNode(
                text=processed,
                embedding=[float(x) for x in emb],
                metadata=metadata,
                id_=doc_id
            ))

        if not rows:
            logger.warning("Batch %d produced no valid rows", batch_idx)
            continue

        # Bulk insert
        try:
            client.insert(
                table_name,
                rows,
                column_names=["id", "text", "embedding", "metadata"]
            )
            total_inserted += len(rows)
            nodes.extend(batch_nodes)
            logger.info(
                "Inserted batch %d: %d rows into %s (total: %d)",
                batch_idx, len(rows), table_name, total_inserted
            )
        except Exception as e:
            logger.exception("Failed to insert batch %d: %s", batch_idx, e)

    if total_inserted == 0:
        logger.error("No documents were successfully inserted")
        return None, []

    store = ClickHouseVectorStore(
        client,
        table_name,
        normalize_vectors=normalize_vectors
    )
    logger.info(
        "Insertion complete: %d documents inserted, %d nodes created",
        total_inserted, len(nodes)
    )
    return store, nodes


def initialize_and_index(
    source: str,
    source_type: str = "folder",
    table_name: str = "novaya",
    batch_size: int = DEFAULT_BATCH_SIZE,
    force_recreate: bool = False,
    lemmatize_for_index: bool = False,
    parallel_embedding: bool = True,
    **db_config
) -> Tuple[Optional[ClickHouseVectorStore], Optional[List[TextNode]]]:
    """Load documents from source and index them.

    Args:
        source: Path to source folder
        source_type: Type of source ('folder' or 'wiki')
        table_name: Target table name
        batch_size: Batch size for processing
        force_recreate: Drop and recreate table
        lemmatize_for_index: Apply lemmatization
        parallel_embedding: Use parallel embedding
        **db_config: Database connection parameters

    Returns:
        Tuple of (vector_store, nodes) or (None, None) on failure
    """
    try:
        # Load documents
        if source_type == "wiki":
            documents = load_wiki_articles(source)
        else:
            documents = load_documents_from_folder(source)

        if not documents:
            logger.error("No documents loaded from source")
            return None, None

        # Connect to database
        with get_clickhouse_client(**db_config) as client:
            # Handle force recreate
            if force_recreate:
                try:
                    from src.db.helpers import validate_table_name
                    client.command(f"DROP TABLE IF EXISTS {validate_table_name(table_name)}")
                    logger.info("Dropped table %s", table_name)
                except Exception as e:
                    logger.debug("Drop failed: %s", e)

            # Create table
            create_table(client, table_name)

            # Assemble chunks
            processed = assemble_documents_from_chunks(documents)

            # Deduplicate
            existing = get_existing_doc_ids(client, table_name)
            new_docs = []

            for doc in processed:
                doc_id = getattr(doc, "doc_id", None) or generate_stable_doc_id(doc)
                if doc_id not in existing:
                    doc.doc_id = doc_id
                    doc.metadata["doc_id"] = doc_id
                    new_docs.append(doc)

            logger.info(
                "Deduplication: %d existing, %d new out of %d total",
                len(existing), len(new_docs), len(processed)
            )

            if not new_docs:
                logger.info("No new documents to add")
                from src.db.helpers import load_existing_data
                return load_existing_data(client, table_name)

            # Insert documents
            return insert_documents_to_clickhouse(
                new_docs,
                client,
                table_name,
                batch_size=batch_size,
                lemmatize_for_index=lemmatize_for_index,
                normalize_vectors=True,
                parallel_embedding=parallel_embedding,
            )

    except Exception as e:
        logger.exception("Initialization failed: %s", e)
        return None, None
