"""Tests for database helper functions."""

import pytest

from src.db.helpers import validate_table_name, table_exists


class TestValidateTableName:
    """Tests for validate_table_name function."""

    def test_valid_names(self):
        """Test valid table names."""
        assert validate_table_name("valid_table") == "valid_table"
        assert validate_table_name("Table123") == "Table123"
        assert validate_table_name("my_table_2") == "my_table_2"

    def test_invalid_names(self):
        """Test invalid table names raise ValueError."""
        with pytest.raises(ValueError, match="Invalid table name"):
            validate_table_name("table-name")

        with pytest.raises(ValueError):
            validate_table_name("table.name")

        with pytest.raises(ValueError):
            validate_table_name("table name")

        with pytest.raises(ValueError):
            validate_table_name("table;DROP TABLE users;")

    def test_sql_injection_prevention(self):
        """Test SQL injection attempts are blocked."""
        malicious_names = [
            "table; DROP TABLE users;",
            "table' OR '1'='1",
            "table--",
            "table/**/",
        ]

        for name in malicious_names:
            with pytest.raises(ValueError):
                validate_table_name(name)


class TestTableExists:
    """Tests for table_exists function."""

    def test_existing_table(self, mock_clickhouse_client):
        """Test detection of existing table."""
        from src.db.helpers import table_exists

        mock_clickhouse_client.command.return_value = None
        assert table_exists(mock_clickhouse_client, "existing_table") is True

    def test_nonexistent_table(self, mock_clickhouse_client):
        """Test detection of non-existent table."""
        from src.db.helpers import table_exists

        mock_clickhouse_client.command.side_effect = Exception("Table not found")
        assert table_exists(mock_clickhouse_client, "missing_table") is False
