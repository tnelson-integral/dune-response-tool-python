"""Tests for wave shoaling."""

import numpy as np
import pytest

from drt.physics.shoaling import shoal_waves


class TestShoalWaves:
    def test_shoaling_increases_height_in_shallow(self):
        """Wave height should increase due to shoaling in shallower water."""
        H1, L1, alpha1 = shoal_waves(
            H0=1.0, h0=100.0, alpha0=0.0, T=10.0, h1=5.0
        )
        assert H1[0] > 1.0

    def test_wavelength_decreases_in_shallow(self):
        """Wavelength should decrease in shallower water."""
        _, L_deep, _ = shoal_waves(H0=1.0, h0=100.0, alpha0=0.0, T=10.0, h1=100.0)
        _, L_shallow, _ = shoal_waves(H0=1.0, h0=100.0, alpha0=0.0, T=10.0, h1=5.0)
        assert L_shallow[0] < L_deep[0]

    def test_refraction_reduces_angle(self):
        """Wave angle should reduce when shoaling."""
        _, _, alpha1 = shoal_waves(H0=1.0, h0=100.0, alpha0=30.0, T=10.0, h1=10.0)
        assert 0 < alpha1[0] < 30.0

    def test_vectorized_input(self):
        """Should handle array inputs."""
        H0 = np.array([1.0, 2.0, 3.0])
        T = np.array([8.0, 10.0, 12.0])
        H1, L1, alpha1 = shoal_waves(H0, 100.0, 0.0, T, 25.0)
        assert H1.shape == (3,)
        assert L1.shape == (3,)
        assert np.all(H1 > 0)
        assert np.all(L1 > 0)
