"""Tests for the linear dispersion relation solver."""

import numpy as np
import pytest

from drt.physics.dispersion import dispersion, G


class TestDispersion:
    def test_deep_water_limit(self):
        """In deep water (kh >> 1), k -> omega^2/g."""
        T = 10.0  # 10 second period
        omega = 2 * np.pi / T
        h = 1000.0  # very deep

        k, n, c = dispersion(omega, h)

        k_deep = omega**2 / G
        assert np.isclose(k[0], k_deep, rtol=1e-3)
        assert np.isclose(n[0], 0.5, rtol=1e-2)

    def test_shallow_water_limit(self):
        """In shallow water (kh << 1), k -> omega/sqrt(gh)."""
        T = 100.0  # very long period
        omega = 2 * np.pi / T
        h = 0.5  # shallow

        k, n, c = dispersion(omega, h)

        k_shallow = omega / np.sqrt(G * h)
        assert np.isclose(k[0], k_shallow, rtol=0.1)
        assert np.isclose(n[0], 1.0, atol=0.05)

    def test_zero_depth_returns_large_k(self):
        """Zero depth should return k = 1e10."""
        omega = np.array([0.5])
        h = np.array([0.0])
        k, n, c = dispersion(omega, h)
        assert k[0] == 1e10
        assert n[0] == 1.0
        assert c[0] == 0.0

    def test_vectorized(self):
        """Should handle arrays of inputs."""
        T = np.array([6.0, 8.0, 10.0, 12.0])
        omega = 2 * np.pi / T
        h = np.full(4, 25.0)

        k, n, c = dispersion(omega, h)

        assert k.shape == (4,)
        assert np.all(k > 0)
        assert np.all((n >= 0.5) & (n <= 1.0))
        assert np.all(c > 0)

    def test_dispersion_relation_satisfied(self):
        """Verify omega^2 = g*k*tanh(k*h) holds."""
        T = 8.0
        omega = 2 * np.pi / T
        h = 15.0

        k, _, _ = dispersion(omega, h)

        residual = omega**2 - G * k[0] * np.tanh(k[0] * h)
        assert abs(residual) < 1e-8
