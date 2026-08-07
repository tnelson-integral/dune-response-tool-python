"""Tests for the Kawamura aeolian transport model."""

import numpy as np
import pytest

from drt.accretion.kawamura import (
    compute_shear_velocity,
    compute_threshold_shear_velocity,
    fetch_limitation,
    kawamura_transport,
    run_accretion,
)
from drt.erosion.palmsten_holman import run_erosion
from drt.grid.profile import build_profile


class TestKawamuraTransport:
    def test_no_transport_below_threshold(self):
        """No transport when shear velocity is below threshold."""
        ustar = np.array([0.01, 0.02, 0.05])
        ustar_thresh = 0.1
        Q = kawamura_transport(ustar, ustar_thresh, Ck=2.78)
        assert np.all(Q == 0.0)

    def test_transport_above_threshold(self):
        """Positive transport when shear velocity exceeds threshold."""
        ustar = np.array([0.5, 0.8, 1.0])
        ustar_thresh = 0.2
        Q = kawamura_transport(ustar, ustar_thresh, Ck=2.78)
        assert np.all(Q > 0.0)

    def test_transport_increases_with_wind(self):
        """Higher wind speed should give more transport."""
        ustar_low = np.array([0.3])
        ustar_high = np.array([0.8])
        Q_low = kawamura_transport(ustar_low, 0.2, Ck=2.78)
        Q_high = kawamura_transport(ustar_high, 0.2, Ck=2.78)
        assert Q_high[0] > Q_low[0]


class TestShearVelocity:
    def test_positive_for_positive_wind(self):
        """Shear velocity should be positive for positive wind speed."""
        ws = np.array([5.0, 10.0, 15.0])
        ustar = compute_shear_velocity(ws, 0.00035)
        assert np.all(ustar > 0)

    def test_increases_with_wind_speed(self):
        """Shear velocity should increase with wind speed."""
        ws = np.array([5.0, 10.0, 15.0])
        ustar = compute_shear_velocity(ws, 0.00035)
        assert np.all(np.diff(ustar) > 0)


class TestFetchLimitation:
    def test_full_fetch_no_reduction(self):
        """No reduction when fetch exceeds critical fetch."""
        Q = np.array([1.0, 1.0, 1.0])
        wind_speed = np.array([10.0, 10.0, 10.0])
        wind_dir = np.array([45.0, 45.0, 45.0])
        beach_width = np.array([200.0, 200.0, 200.0])

        Qtot = fetch_limitation(Q, wind_speed, wind_dir, beach_width)
        # With very wide beach, fetch should exceed critical fetch
        # Result should be Q * cos(45) = Q * 0.707
        expected = Q * np.cos(np.radians(45))
        np.testing.assert_allclose(Qtot, expected, rtol=0.01)

    def test_zero_beach_width_no_transport(self):
        """Zero beach width should give zero transport."""
        Q = np.array([1.0])
        wind_speed = np.array([10.0])
        wind_dir = np.array([45.0])
        beach_width = np.array([0.0])

        Qtot = fetch_limitation(Q, wind_speed, wind_dir, beach_width)
        assert Qtot[0] == 0.0


class TestRunAccretion:
    def test_accretion_produces_output(self, sample_scenario):
        """Full accretion pipeline should produce results."""
        scenario = build_profile(sample_scenario)
        scenario = run_erosion(scenario)
        scenario = run_accretion(scenario)

        assert scenario.accretion_results is not None
        assert len(scenario.accretion_results.dV) == len(scenario.timing.times)
        assert np.all(scenario.accretion_results.dV >= 0)
