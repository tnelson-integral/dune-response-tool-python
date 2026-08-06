"""Tests for interpolation utilities."""

import numpy as np
import pytest

from drt.utils.interpolation import interp1gap, linterp


class TestInterp1Gap:
    def test_basic_interpolation(self):
        """Basic linear interpolation should match np.interp."""
        x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
        v = np.array([0, 2, 4, 6, 8, 10], dtype=float)
        xq = np.array([0.5, 1.5, 2.5, 3.5, 4.5])

        result = interp1gap(x, v, xq)
        expected = np.interp(xq, x, v)
        np.testing.assert_allclose(result, expected)

    def test_gap_filling(self):
        """Should fill NaN values within gaps smaller than maxgap."""
        x = np.array([0, 1, 2, 5, 6, 7], dtype=float)
        v = np.array([0, 1, 2, 5, 6, 7], dtype=float)
        xq = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=float)

        # maxgap=4 should NaN out values between x=2 and x=5 (gap=3, but maxgap=2)
        result = interp1gap(x, v, xq, maxgap=2.0)
        # Points at x=3, x=4 are in the gap (between x=2 and x=5, gap=3 > maxgap=2)
        assert np.isnan(result[3])
        assert np.isnan(result[4])
        # Points at x=0,1,2,5,6,7 should be valid
        assert not np.isnan(result[0])
        assert not np.isnan(result[5])

    def test_nan_input_handling(self):
        """Should handle NaN values in input gracefully."""
        x = np.array([0, 1, 2, 3, 4, 5], dtype=float)
        v = np.array([0, 1, np.nan, 3, 4, 5], dtype=float)
        xq = np.array([0.5, 1.5, 2.5, 3.5, 4.5])

        result = interp1gap(x, v, xq)
        # Should interpolate over the NaN
        assert not np.any(np.isnan(result))

    def test_infinite_maxgap(self):
        """With infinite maxgap, should interpolate everything."""
        x = np.array([0, 10], dtype=float)
        v = np.array([0, 10], dtype=float)
        xq = np.array([5.0])

        result = interp1gap(x, v, xq, maxgap=np.inf)
        assert np.isclose(result[0], 5.0)


class TestLinterp:
    def test_exact_points(self):
        """Should return exact values at data points."""
        x = np.array([0, 1, 2, 3], dtype=float)
        y = np.array([0, 10, 20, 30], dtype=float)

        assert np.isclose(linterp(x, y, 1.0), 10.0)
        assert np.isclose(linterp(x, y, 2.0), 20.0)

    def test_midpoint(self):
        """Should interpolate correctly at midpoints."""
        x = np.array([0, 1, 2], dtype=float)
        y = np.array([0, 10, 20], dtype=float)

        assert np.isclose(linterp(x, y, 0.5), 5.0)
        assert np.isclose(linterp(x, y, 1.5), 15.0)

    def test_array_input(self):
        """Should handle array query points."""
        x = np.array([0, 1, 2], dtype=float)
        y = np.array([0, 10, 20], dtype=float)
        xx = np.array([0.5, 1.0, 1.5])

        result = linterp(x, y, xx)
        expected = np.array([5.0, 10.0, 15.0])
        np.testing.assert_allclose(result, expected)
