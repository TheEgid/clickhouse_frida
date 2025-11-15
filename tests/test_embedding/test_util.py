"""Tests for embedding utilities."""

import pytest
import numpy as np

from src.embedding.util import is_finite_vector, normalize_vector


class TestIsFiniteVector:
    """Tests for is_finite_vector function."""

    def test_valid_vector(self):
        """Test valid finite vector."""
        vec = [1.0, 2.0, 3.0, 4.0]
        assert is_finite_vector(vec) is True

    def test_vector_with_nan(self):
        """Test vector containing NaN."""
        vec = [1.0, float('nan'), 3.0]
        assert is_finite_vector(vec) is False

    def test_vector_with_inf(self):
        """Test vector containing infinity."""
        vec = [1.0, float('inf'), 3.0]
        assert is_finite_vector(vec) is False

    def test_empty_vector(self):
        """Test empty vector."""
        vec = []
        assert is_finite_vector(vec) is True

    def test_numpy_array(self):
        """Test with numpy array."""
        vec = np.array([1.0, 2.0, 3.0])
        assert is_finite_vector(vec) is True


class TestNormalizeVector:
    """Tests for normalize_vector function."""

    def test_normalize_basic(self):
        """Test basic normalization."""
        vec = [3.0, 4.0]  # Length = 5
        result = normalize_vector(vec)

        # Check length is 1
        length = np.linalg.norm(result)
        assert abs(length - 1.0) < 1e-6

    def test_normalize_already_normalized(self):
        """Test normalizing already normalized vector."""
        vec = [1.0, 0.0, 0.0]
        result = normalize_vector(vec)

        assert abs(result[0] - 1.0) < 1e-6
        assert abs(result[1]) < 1e-6
        assert abs(result[2]) < 1e-6

    def test_normalize_zero_vector(self):
        """Test normalizing zero vector."""
        vec = [0.0, 0.0, 0.0]
        result = normalize_vector(vec)

        # Should return original (avoid division by zero)
        assert result == vec

    def test_normalize_preserves_direction(self):
        """Test that normalization preserves direction."""
        vec = [1.0, 2.0, 3.0]
        result = normalize_vector(vec)

        # Direction should be same (cosine = 1)
        cos_sim = np.dot(vec, result) / (np.linalg.norm(vec) * np.linalg.norm(result))
        assert abs(cos_sim - 1.0) < 1e-6
