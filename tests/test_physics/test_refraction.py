"""Tests for wave refraction (Snell's law)."""

import numpy as np
import pytest

from drt.physics.refraction import snells


class TestSnells:
    def test_normal_incidence_stays_normal(self):
        """Waves arriving at normal incidence (0 degrees) should stay at 0."""
        alpha = snells(alpha0=0.0, h0=100.0, T=10.0, d=25.0)
        assert np.isclose(alpha[0], 0.0, atol=1e-6)

    def test_refraction_toward_normal(self):
        """Waves should refract toward normal when shoaling."""
        alpha = snells(alpha0=30.0, h0=100.0, T=10.0, d=10.0)
        assert 0 < alpha[0] < 30.0

    def test_symmetry(self):
        """Positive and negative angles should give symmetric results."""
        alpha_pos = snells(alpha0=20.0, h0=50.0, T=8.0, d=10.0)
        alpha_neg = snells(alpha0=-20.0, h0=50.0, T=8.0, d=10.0)
        assert np.isclose(alpha_pos[0], -alpha_neg[0], atol=1e-6)

    def test_same_depth_no_change(self):
        """No refraction if source and target depth are the same."""
        alpha = snells(alpha0=25.0, h0=25.0, T=10.0, d=25.0)
        assert np.isclose(alpha[0], 25.0, atol=1e-4)
