

import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llama_index.core import Document, Settings
from llama_index.core.schema import TextNode

from src.db.clickhouse_client import get_clickhouse_client, create_table
from src.db.vector_store import ClickHouseVectorStore
from src.db.helpers import get_existing_doc_ids, load_existing_data
from src.ingestion.loader import initialize_and_index, load_documents_from_folder
from src.ingestion.assembler import assemble_documents_from_chunks
from src.embedding.model import FridaEmbedding
from src.utils.hashing import generate_stable_doc_id
from src.export.to_json import export_to_json


# =====================================================================
# Configuration
# =====================================================================

DB_CONFIG = {
    "host": "192.168.1.77",
    "port": 9000,
    "username": "default",
    "password": "",
    "database": "default",
}


# =====================================================================
# Helper Functions
# =====================================================================

def print_header(title: str) -> None:
    """Print formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def print_result(label: str, value: Any) -> None:
    """Print formatted result."""
    print(f"✓ {label}: {value}")


def print_search_results(results: List[Dict], max_text_len: int = 100) -> None:
    """Print formatted search results."""
    if not results:
        print("No results found")
        return

    print(f"\nFound {len(results)} results:\n")
    for i, result in enumerate(results, 1):
        dist = result.get('dist', 0)
        text = result.get('text', '')[:max_text_len]
        metadata_str = result.get('metadata', '{}')

        try:
            metadata = json.loads(metadata_str) if isinstance(metadata_str, str) else metadata_str
            source = metadata.get('source', 'unknown')
        except:
            source = 'unknown'

        print(f"{i}. Distance: {dist:.4f} | Source: {source}")
        print(f"   {text}...")
        print()


def wait_for_user() -> None:
    """Wait for user to press Enter."""
    input("\nPress Enter to continue...")


# =====================================================================
# Example 1: Basic Indexing and Search
# =====================================================================

def example_1_basic_indexing():
    """Example 1: Basic document indexing and search."""
    print_header("Example 1: Basic Indexing and Search")

    # Step 1: Create sample documents
    print("Step 1: Creating sample documents...")
    documents = [
        Document(
            text="Machine learning is a subset of artificial intelligence that focuses on learning from data.",
            metadata={"source": "ml_intro", "topic": "AI", "difficulty": "beginner"}
        ),
        Document(
            text="Neural networks are computational models inspired by biological neural networks in the brain.",
            metadata={"source": "nn_basics", "topic": "Deep Learning", "difficulty": "intermediate"}
        ),
        Document(
            text="Python is a versatile programming language widely used in data science and web development.",
            metadata={"source": "python_intro", "topic": "Programming", "difficulty": "beginner"}
        ),
        Document(
            text="Vector databases enable efficient similarity search using embeddings.",
            metadata={"source": "vector_db", "topic": "Database", "difficulty": "advanced"}
        ),
    ]
    print_result("Documents created", len(documents))

    # Step 2: Index documents
    print("\nStep 2: Indexing documents to ClickHouse...")
    try:
        store, nodes = initialize_and_index(
            source=None,  # We're providing documents directly
            table_name="example_basic",
            batch_size=10,
            force_recreate=True,
            **DB_CONFIG
        )

        # Manual indexing since we have Document objects
        with get_clickhouse_client(**DB_CONFIG) as client:
            create_table(client, "example_basic")

            from src.ingestion.loader import insert_documents_to_clickhouse
            store, nodes = insert_documents_to_clickhouse(
                documents,
                client,
                "example_basic",
                batch_size=10,
            )

        print_result("Documents indexed", len(nodes))
        print_result("Table created", "example_basic")
    except Exception as e:
        print(f"✗ Indexing failed: {e}")
        return

    # Step 3: Perform search
    print("\nStep 3: Searching for similar documents...")
    embed_model = FridaEmbedding()
    Settings.embed_model = embed_model

    query = "What is artificial intelligence?"
    print(f"Query: '{query}'")

    with get_clickhouse_client(**DB_CONFIG) as client:
        store = ClickHouseVectorStore(client, "example_basic")

        query_emb = embed_model.get_embedding(query)
        results = store.search_by_cosine(query_emb, limit=3)

        print_search_results(results)

    print("✅ Example 1 completed!")


# =====================================================================
# Example 2: Document Loading from Folder
# =====================================================================

def example_2_folder_loading():
    """Example 2: Load documents from folder."""
    print_header("Example 2: Loading Documents from Folder")

    # Step 1: Create sample folder
    print("Step 1: Creating sample document folder...")
    sample_dir = Path("./example_documents")
    sample_dir.mkdir(exist_ok=True)

    sample_files = {
        "ai_basics.txt": "Artificial Intelligence (AI) is the simulation of human intelligence by machines.",
        "ml_guide.md": "# Machine Learning\n\nMachine learning enables computers to learn without explicit programming.",
        "python_tutorial.txt": "Python is known for its simple syntax and extensive library ecosystem.",
        "data_science.md": "# Data Science\n\nData science combines statistics, programming, and domain expertise.",
    }

    for filename, content in sample_files.items():
        (sample_dir / filename).write_text(content, encoding='utf-8')

    print_result("Files created", len(sample_files))
    print_result("Location", sample_dir.absolute())

    # Step 2: Load documents
    print("\nStep 2: Loading documents from folder...")
    try:
        docs = load_documents_from_folder(str(sample_dir))
        print_result("Documents loaded", len(docs))

        # Show metadata
        print("\nDocument metadata:")
        for doc in docs:
            print(f"  • {doc.metadata['file_name']} ({doc.metadata['file_type']})")
    except Exception as e:
        print(f"✗ Loading failed: {e}")
        return

    # Step 3: Index loaded documents
    print("\nStep 3: Indexing loaded documents...")
    try:
        store, nodes = initialize_and_index(
            source=str(sample_dir),
            source_type="folder",
            table_name="example_folder",
            batch_size=10,
            force_recreate=True,
            **DB_CONFIG
        )
        print_result("Indexed", len(nodes))
    except Exception as e:
        print(f"✗ Indexing failed: {e}")

    print("✅ Example 2 completed!")


# =====================================================================
# Example 3: Metadata Filtering
# =====================================================================

def example_3_metadata_filtering():
    """Example 3: Search with metadata filtering."""
    print_header("Example 3: Search with Metadata Filtering")

    # Step 1: Create documents with rich metadata
    print("Step 1: Creating documents with metadata...")
    documents = [
        Document(
            text="Python basics for beginners",
            metadata={"language": "python", "level": "beginner", "category": "tutorial"}
        ),
        Document(
            text="Advanced Python patterns",
            metadata={"language": "python", "level": "advanced", "category": "guide"}
        ),
        Document(
            text="JavaScript basics for beginners",
            metadata={"language": "javascript", "level": "beginner", "category": "tutorial"}
        ),
        Document(
            text="Python data science libraries",
            metadata={"language": "python", "level": "intermediate", "category": "reference"}
        ),
    ]

    # Index documents
    print("\nStep 2: Indexing documents...")
    with get_clickhouse_client(**DB_CONFIG) as client:
        from src.ingestion.loader import insert_documents_to_clickhouse
        store, nodes = insert_documents_to_clickhouse(
            documents,
            client,
            "example_filtering",
            batch_size=10,
        )
    print_result("Indexed", len(nodes))

    # Step 3: Search with filters
    print("\nStep 3: Searching with metadata filters...")
    embed_model = FridaEmbedding()

    query = "programming tutorial"
    query_emb = embed_model.get_embedding(query)

    with get_clickhouse_client(**DB_CONFIG) as client:
        store = ClickHouseVectorStore(client, "example_filtering")

        # Search 1: All results
        print(f"\n🔍 Query: '{query}' (no filter)")
        results = store.search_by_cosine(query_emb, limit=5)
        print_search_results(results)

        # Search 2: Filter by language
        print(f"\n🔍 Query: '{query}' (language=python)")
        results = store.search_by_cosine(
            query_emb,
            limit=5,
            filter_metadata={"language": "python"}
        )
        print_search_results(results)

        # Search 3: Filter by level
        print(f"\n🔍 Query: '{query}' (level=beginner)")
        results = store.search_by_cosine(
            query_emb,
            limit=5,
            filter_metadata={"level": "beginner"}
        )
        print_search_results(results)

    print("✅ Example 3 completed!")


# =====================================================================
# Example 4: Batch Processing
# =====================================================================

def example_4_batch_processing():
    """Example 4: Large-scale batch processing."""
    print_header("Example 4: Batch Processing")

    # Step 1: Generate many documents
    print("Step 1: Generating documents...")
    num_docs = 200
    documents = []

    topics = ["AI", "ML", "Database", "Python", "Web Dev"]
    for i in range(num_docs):
        topic = topics[i % len(topics)]
        documents.append(Document(
            text=f"Document {i} about {topic}. " * 5,  # Make it longer
            metadata={
                "doc_id": f"doc_{i}",
                "topic": topic,
                "batch": i // 50,
            }
        ))

    print_result("Documents generated", len(documents))

    # Step 2: Batch indexing with timing
    print("\nStep 2: Batch indexing...")
    batch_sizes = [32, 64, 128]

    for batch_size in batch_sizes:
        print(f"\n  Testing batch_size={batch_size}...")

        start_time = time.time()

        with get_clickhouse_client(**DB_CONFIG) as client:
            from src.ingestion.loader import insert_documents_to_clickhouse
            store, nodes = insert_documents_to_clickhouse(
                documents,
                client,
                f"example_batch_{batch_size}",
                batch_size=batch_size,
            )

        elapsed = time.time() - start_time
        docs_per_sec = len(documents) / elapsed

        print_result(f"  Time", f"{elapsed:.2f}s")
        print_result(f"  Throughput", f"{docs_per_sec:.1f} docs/sec")

    print("\n✅ Example 4 completed!")


# =====================================================================
# Example 5: Document Assembly
# =====================================================================

def example_5_document_assembly():
    """Example 5: Assembling chunked documents."""
    print_header("Example 5: Document Assembly from Chunks")

    # Step 1: Create chunked documents
    print("Step 1: Creating chunked documents...")
    chunks = [
        Document(
            text="Chapter 1: Introduction to machine learning.",
            metadata={"url": "http://example.com/ml-guide", "chunk_index": 0, "title": "ML Guide"}
        ),
        Document(
            text="Chapter 2: Supervised learning algorithms.",
            metadata={"url": "http://example.com/ml-guide", "chunk_index": 1, "title": "ML Guide"}
        ),
        Document(
            text="Chapter 3: Unsupervised learning techniques.",
            metadata={"url": "http://example.com/ml-guide", "chunk_index": 2, "title": "ML Guide"}
        ),
        Document(
            text="Introduction to Python programming.",
            metadata={"url": "http://example.com/python", "chunk_index": 0, "title": "Python"}
        ),
        Document(
            text="Python data structures and algorithms.",
            metadata={"url": "http://example.com/python", "chunk_index": 1, "title": "Python"}
        ),
        Document(
            text="Standalone document without chunks.",
            metadata={"source": "standalone"}
        ),
    ]

    print_result("Chunks created", len(chunks))

    # Step 2: Assemble chunks
    print("\nStep 2: Assembling chunks...")
    assembled = assemble_documents_from_chunks(chunks)

    print_result("Documents after assembly", len(assembled))

    print("\nAssembled documents:")
    for doc in assembled:
        if doc.metadata.get("assembled_from_chunks"):
            print(f"\n  📄 {doc.metadata.get('title', 'Unknown')}")
            print(f"     URL: {doc.metadata['url']}")
            print(f"     Chunks: {doc.metadata['chunks_count']}")
            print(f"     Text preview: {doc.text[:100]}...")
        else:
            print(f"\n  📄 Standalone")
            print(f"     Text: {doc.text[:50]}...")

    # Step 3: Index assembled documents
    print("\nStep 3: Indexing assembled documents...")
    with get_clickhouse_client(**DB_CONFIG) as client:
        from src.ingestion.loader import insert_documents_to_clickhouse
        store, nodes = insert_documents_to_clickhouse(
            assembled,
            client,
            "example_assembly",
            batch_size=10,
        )

    print_result("Indexed", len(nodes))
    print("✅ Example 5 completed!")


# =====================================================================
# Example 6: Incremental Updates
# =====================================================================

def example_6_incremental_updates():
    """Example 6: Incremental document updates."""
    print_header("Example 6: Incremental Updates")

    # Step 1: Initial load
    print("Step 1: Initial document load...")
    initial_docs = [
        Document(text="Initial doc 1", metadata={"doc_id": "doc_1", "version": 1}),
        Document(text="Initial doc 2", metadata={"doc_id": "doc_2", "version": 1}),
        Document(text="Initial doc 3", metadata={"doc_id": "doc_3", "version": 1}),
    ]

    with get_clickhouse_client(**DB_CONFIG) as client:
        from src.ingestion.loader import insert_documents_to_clickhouse

        # Force recreate for fresh start
        client.command("DROP TABLE IF EXISTS example_incremental")
        create_table(client, "example_incremental")

        store, nodes = insert_documents_to_clickhouse(
            initial_docs,
            client,
            "example_incremental",
        )

        initial_count = store.count()
        print_result("Initial count", initial_count)

    # Step 2: Add new documents
    print("\nStep 2: Adding new documents...")
    new_docs = [
        Document(text="Initial doc 1", metadata={"doc_id": "doc_1", "version": 1}),  # Duplicate
        Document(text="New doc 4", metadata={"doc_id": "doc_4", "version": 1}),      # New
        Document(text="New doc 5", metadata={"doc_id": "doc_5", "version": 1}),      # New
    ]

    with get_clickhouse_client(**DB_CONFIG) as client:
        # Get existing IDs
        existing_ids = get_existing_doc_ids(client, "example_incremental")
        print_result("Existing IDs", len(existing_ids))

        # Filter new documents
        truly_new = []
        for doc in new_docs:
            doc_id = doc.metadata.get("doc_id") or generate_stable_doc_id(doc)
            if doc_id not in existing_ids:
                truly_new.append(doc)

        print_result("New documents to add", len(truly_new))

        # Insert only new documents
        if truly_new:
            store, nodes = insert_documents_to_clickhouse(
                truly_new,
                client,
                "example_incremental",
            )

        final_count = store.count()
        print_result("Final count", final_count)
        print_result("Added", final_count - initial_count)

    print("✅ Example 6 completed!")


# =====================================================================
# Example 7: Export and Backup
# =====================================================================

def example_7_export_backup():
    """Example 7: Export data for backup."""
    print_header("Example 7: Export and Backup")

    # Step 1: Create and index documents
    print("Step 1: Creating sample data...")
    documents = [
        Document(text=f"Document {i} content", metadata={"id": i, "category": f"cat_{i%3}"})
        for i in range(20)
    ]

    with get_clickhouse_client(**DB_CONFIG) as client:
        from src.ingestion.loader import insert_documents_to_clickhouse
        store, nodes = insert_documents_to_clickhouse(
            documents,
            client,
            "example_export",
        )

    print_result("Documents indexed", len(nodes))

    # Step 2: Export to JSON
    print("\nStep 2: Exporting to JSON...")
    export_dir = Path("./exports")
    export_dir.mkdir(exist_ok=True)

    with get_clickhouse_client(**DB_CONFIG) as client:
        store, nodes = load_existing_data(client, "example_export")

        if nodes:
            # Export without embeddings (smaller file)
            export_file = export_dir / "backup_no_embeddings.json"
            export_to_json(store, nodes, str(export_file), include_embeddings=False)
            print_result("Exported", export_file)
            print_result("File size", f"{export_file.stat().st_size / 1024:.1f} KB")

            # Export with embeddings (full backup)
            export_file_full = export_dir / "backup_full.json"
            export_to_json(store, nodes, str(export_file_full), include_embeddings=True)
            print_result("Exported (full)", export_file_full)
            print_result("File size", f"{export_file_full.stat().st_size / 1024:.1f} KB")

    # Step 3: Export metadata stats
    print("\nStep 3: Exporting metadata statistics...")
    from src.export.to_json import export_metadata_stats

    with get_clickhouse_client(**DB_CONFIG) as client:
        store, nodes = load_existing_data(client, "example_export")

        if nodes:
            stats_file = export_dir / "metadata_stats.json"
            export_metadata_stats(nodes, str(stats_file))
            print_result("Stats exported", stats_file)

            # Show stats
            with open(stats_file) as f:
                stats = json.load(f)
                print("\nStatistics:")
                print(f"  Total documents: {stats['total_documents']}")
                print(f"  Sources: {list(stats['sources'].keys())}")

    print("✅ Example 7 completed!")


# =====================================================================
# Example 8: Performance Benchmarking
# =====================================================================

def example_8_performance_benchmark():
    """Example 8: Performance benchmarking."""
    print_header("Example 8: Performance Benchmarking")

    # Step 1: Create test dataset
    print("Step 1: Creating test dataset...")
    num_docs = 1000
    documents = [
        Document(
            text=f"Document {i} with content about topic {i % 10}. " * 10,
            metadata={"doc_id": f"bench_{i}", "topic": i % 10}
        )
        for i in range(num_docs)
    ]

    print_result("Documents created", len(documents))

    # Step 2: Benchmark indexing
    print("\nStep 2: Benchmarking indexing...")

    start_time = time.time()

    with get_clickhouse_client(**DB_CONFIG) as client:
        from src.ingestion.loader import insert_documents_to_clickhouse
        store, nodes = insert_documents_to_clickhouse(
            documents,
            client,
            "example_benchmark",
            batch_size=64,
            parallel_embedding=True,
        )

    index_time = time.time() - start_time

    print_result("Indexing time", f"{index_time:.2f}s")
    print_result("Throughput", f"{num_docs / index_time:.1f} docs/sec")

    # Step 3: Benchmark search
    print("\nStep 3: Benchmarking search...")

    embed_model = FridaEmbedding()
    test_queries = [
        "topic information",
        "document content",
        "specific data",
    ]

    total_search_time = 0
    num_searches = 50

    with get_clickhouse_client(**DB_CONFIG) as client:
        store = ClickHouseVectorStore(client, "example_benchmark")

        # Warmup
        query_emb = embed_model.get_embedding(test_queries[0])
        store.search_by_cosine(query_emb, limit=10)

        # Benchmark
        for i in range(num_searches):
            query = test_queries[i % len(test_queries)]

            start = time.time()
            query_emb = embed_model.get_embedding(query)
            results = store.search_by_cosine(query_emb, limit=10)
            total_search_time += time.time() - start

    avg_search_time = total_search_time / num_searches

    print_result("Searches performed", num_searches)
    print_result("Average search time", f"{avg_search_time * 1000:.2f}ms")
    print_result("Queries per second", f"{1 / avg_search_time:.1f}")

    print("✅ Example 8 completed!")


# =====================================================================
# Example 9: Error Handling
# =====================================================================

def example_9_error_handling():
    """Example 9: Error handling and recovery."""
    print_header("Example 9: Error Handling")

    print("Step 1: Testing invalid table names...")
    try:
        from src.db.helpers import validate_table_name
        validate_table_name("invalid-table-name")
        print("✗ Should have raised ValueError")
    except ValueError as e:
        print_result("Caught expected error", str(e))

    print("\nStep 2: Testing connection errors...")
    try:
        with get_clickhouse_client(host="invalid-host", port=9999) as client:
            client.command("SELECT 1")
        print("✗ Should have raised connection error")
    except Exception as e:
        print_result("Caught connection error", type(e).__name__)

    print("\nStep 3: Testing invalid embeddings...")
    from src.embedding.util import is_finite_vector

    test_vectors = [
        ([1.0, 2.0, 3.0], True, "Valid vector"),
        ([1.0, float('nan'), 3.0], False, "Vector with NaN"),
        ([1.0, float('inf'), 3.0], False, "Vector with Inf"),
    ]

    for vec, expected, desc in test_vectors:
        result = is_finite_vector(vec)
        status = "✓" if result == expected else "✗"
        print(f"  {status} {desc}: {result}")

    print("✅ Example 9 completed!")


# =====================================================================
# Example 10: Advanced Query Patterns
# =====================================================================

def example_10_advanced_queries():
    """Example 10: Advanced query patterns."""
    print_header("Example 10: Advanced Query Patterns")

    # Setup data
    print("Step 1: Setting up diverse dataset...")
    documents = [
        Document(
            text="Python machine learning tutorial for beginners",
            metadata={"language": "python", "topic": "ml", "level": "beginner"}
        ),
        Document(
            text="Advanced deep learning with PyTorch",
            metadata={"language": "python", "topic": "dl", "level": "advanced"}
        ),
        Document(
            text="JavaScript web development guide",
            metadata={"language": "javascript", "topic": "web", "level": "intermediate"}
        ),
        Document(
            text="Python data analysis with pandas",
            metadata={"language": "python", "topic": "data", "level": "intermediate"}
        ),
    ]

    with get_clickhouse_client(**DB_CONFIG) as client:
        from src.ingestion.loader import insert_documents_to_clickhouse
        store, nodes = insert_documents_to_clickhouse(
            documents,
            client,
            "example_advanced",
        )

    # Query patterns
    print("\nStep 2: Testing different query patterns...")
    embed_model = FridaEmbedding()

    queries = [
        ("python tutorial", None, "General search"),
        ("python tutorial", {"level": "beginner"}, "Beginner-only"),
        ("programming", {"language": "python"}, "Python-specific"),
    ]

    with get_clickhouse_client(**DB_CONFIG) as client:
        store = ClickHouseVectorStore(client, "example_advanced")

        for query_text, filters, desc in queries:
            print(f"\n🔍 {desc}")
            print(f"   Query: '{query_text}'")
            if filters:
                print(f"   Filters: {filters}")

            query_emb = embed_model.get_embedding(query_text)
            results = store.search_by_cosine(
                query_emb,
                limit=3,
                filter_metadata=filters
            )

            print(f"   Results: {len(results)}")
            for i, result in enumerate(results[:2], 1):
                text = result['text'][:60]
                print(f"     {i}. {text}...")

    print("\n✅ Example 10 completed!")


# =====================================================================
# Main Runner
# =====================================================================

def main():
    """Run examples based on command line argument."""
    examples = {
        "1": ("Basic Indexing", example_1_basic_indexing),
        "2": ("Folder Loading", example_2_folder_loading),
        "3": ("Metadata Filtering", example_3_metadata_filtering),
        "4": ("Batch Processing", example_4_batch_processing),
        "5": ("Document Assembly", example_5_document_assembly),
        "6": ("Incremental Updates", example_6_incremental_updates),
        "7": ("Export & Backup", example_7_export_backup),
        "8": ("Performance Benchmark", example_8_performance_benchmark),
        "9": ("Error Handling", example_9_error_handling),
        "10": ("Advanced Queries", example_10_advanced_queries),
    }

    if len(sys.argv) < 2:
        print("\n" + "="*70)
        print("  ClickHouse Vector Store - Usage Examples")
        print("="*70)
        print("\nAvailable examples:\n")
        for key, (name, _) in examples.items():
            print(f"  {key}. {name}")
        print("\nUsage:")
        print("  python examples/usage_examples.py <number>")
        print("  python examples/usage_examples.py all")
        print("\nExamples:")
        print("  python examples/usage_examples.py 1")
        print("  python examples/usage_examples.py all")
        print("="*70 + "\n")
        return

    arg = sys.argv[1].lower()

    if arg == "all":
        print("\n" + "🚀 Running All Examples ".center(70, "="))
        for key, (name, func) in examples.items():
            try:
                func()
                wait_for_user()
            except Exception as e:
                print(f"\n❌ Example {key} failed: {e}")
                import traceback
                traceback.print_exc()
        print("\n" + "✨ All Examples Completed ".center(70, "=") + "\n")

    elif arg in examples:
        name, func = examples[arg]
        try:
            func()
        except Exception as e:
            print(f"\n❌ Example failed: {e}")
            import traceback
            traceback.print_exc()

    else:
        print(f"Unknown example: {arg}")
        print("Use 'all' or a number 1-10")


if __name__ == "__main__":
    main()
