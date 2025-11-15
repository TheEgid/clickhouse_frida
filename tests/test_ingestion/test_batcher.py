"""Tests for batcher utility."""

import pytest

from src.ingestion.batcher import batch


class TestBatch:
    """Tests for batch function."""

    def test_batch_even_division(self):
        """Test batching with even division."""
        items = list(range(10))
        batches = list(batch(items, 5))

        assert len(batches) == 2
        assert batches[0] == [0, 1, 2, 3, 4]
        assert batches[1] == [5, 6, 7, 8, 9]

    def test_batch_uneven_division(self):
        """Test batching with uneven division."""
        items = list(range(7))
        batches = list(batch(items, 3))

        assert len(batches) == 3
        assert batches[0] == [0, 1, 2]
        assert batches[1] == [3, 4, 5]
        assert batches[2] == [6]

    def test_batch_single_item(self):
        """Test batching single item."""
        items = [1]
        batches = list(batch(items, 5))

        assert len(batches) == 1
        assert batches[0] == [1]

    def test_batch_empty(self):
        """Test batching empty iterable."""
        items = []
        batches = list(batch(items, 5))

        assert len(batches) == 0

    def test_batch_generator(self):
        """Test batching with generator."""
        def gen():
            for i in range(5):
                yield i

        batches = list(batch(gen(), 2))

        assert len(batches) == 3
        assert batches[-1] == [4]
