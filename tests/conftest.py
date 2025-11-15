"""Pytest configuration and fixtures."""

import os
import pytest
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock

import clickhouse_connect
from llama_index.core import Document

from src.db.clickhouse_client import get_clickhouse_client, create_table
from src.embedding.model import FridaEmbedding


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_documents() -> list[Document]:
    """Create sample documents for testing."""
    return [
        Document(
            text="Machine learning is a subset of artificial intelligence.",
            metadata={"source": "test", "topic": "AI", "doc_id": "doc1"}
        ),
        Document(
            text="Python is a popular programming language.",
            metadata={"source": "test", "topic": "Programming", "doc_id": "doc2"}
        ),
        Document(
            text="Vector databases enable semantic search.",
            metadata={"source": "test", "topic": "Database", "doc_id": "doc3"}
        ),
    ]


@pytest.fixture
def sample_text_files(temp_dir: Path) -> Path:
    """Create sample text files in temp directory."""
    files_dir = temp_dir / "documents"
    files_dir.mkdir()

    (files_dir / "doc1.txt").write_text("Machine learning content", encoding="utf-8")
    (files_dir / "doc2.txt").write_text("Python programming content", encoding="utf-8")
    (files_dir / "doc3.md").write_text("# Database\n\nVector search content", encoding="utf-8")

    return files_dir


@pytest.fixture
def sample_html_files(temp_dir: Path) -> Path:
    """Create sample HTML files in temp directory."""
    html_dir = temp_dir / "wiki"
    html_dir.mkdir()

    html_content = """
    <html>
    <head><title>Test Article</title></head>
    <body>
        <h1>Main Title</h1>
        <p>This is a paragraph with content.</p>
        <script>console.log('should be removed');</script>
        <p>Another paragraph here.</p>
    </body>
    </html>
    """

    (html_dir / "article1.html").write_text(html_content, encoding="utf-8")
    return html_dir


@pytest.fixture
def mock_clickhouse_client(mocker):
    """Mock ClickHouse client for testing without actual DB."""
    mock_client = MagicMock(spec=clickhouse_connect.driver.Client)

    # Mock common operations
    mock_client.command.return_value = None
    mock_client.query.return_value = MagicMock(
        result_rows=[],
        column_names=["id", "text", "metadata", "dist"]
    )
    mock_client.insert.return_value = None

    mocker.patch(
        "clickhouse_connect.get_client",
        return_value=mock_client
    )

    return mock_client


@pytest.fixture
def mock_embedding_model(mocker):
    """Mock embedding model for testing."""
    mock_model = MagicMock(spec=FridaEmbedding)

    # Return dummy embeddings
    def get_embedding(text: str) -> list[float]:
        return [0.1, 0.2, 0.3, 0.4, 0.5] * 10  # 50-dim vector

    def get_embeddings(texts: list[str]) -> list[list[float]]:
        return [get_embedding(t) for t in texts]

    mock_model.get_embedding = get_embedding
    mock_model.get_embeddings = get_embeddings

    mocker.patch("src.embedding.model.FridaEmbedding", return_value=mock_model)

    return mock_model


@pytest.fixture(scope="session")
def clickhouse_config() -> dict:
    """ClickHouse configuration for integration tests."""
    return {
        "host": os.getenv("CLICKHOUSE_HOST", "localhost"),
        "port": int(os.getenv("CLICKHOUSE_PORT", "9000")),
        "username": os.getenv("CLICKHOUSE_USER", "default"),
        "password": os.getenv("CLICKHOUSE_PASSWORD", ""),
        "database": os.getenv("CLICKHOUSE_DATABASE", "test_db"),
    }
