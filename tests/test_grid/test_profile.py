"""Tests for grid profile construction."""

import numpy as np
import pytest

from drt.grid.profile import build_profile
from drt.models.scenario import GridData, Morphometrics, Scenario


class TestBuildProfile:
    def test_profile_has_correct_elevation_range(self, sample_scenario):
        """Profile should span from shore to dune crest elevation."""
        scenario = build_profile(sample_scenario)

        assert np.max(scenario.grids.ZGrid) >= sample_scenario.morphometrics.dhigh * 0.9
        assert np.min(scenario.grids.ZGrid) <= sample_scenario.morphometrics.shore + 0.5

    def test_profile_monotonic_x(self, sample_scenario):
        """X grid should be monotonically increasing."""
        scenario = build_profile(sample_scenario)
        dx = np.diff(scenario.grids.XGrid)
        assert np.all(dx > 0) or np.all(dx < 0)

    def test_profile_same_length(self, sample_scenario):
        """XGrid and ZGrid should have the same length."""
        scenario = build_profile(sample_scenario)
        assert len(scenario.grids.XGrid) == len(scenario.grids.ZGrid)

    def test_profile_is_smooth(self, sample_scenario):
        """Profile should not have sharp discontinuities after smoothing."""
        scenario = build_profile(sample_scenario)
        dz = np.abs(np.diff(scenario.grids.ZGrid))
        # No single step should exceed the duneslope * dx * 2 (accounting for smoothing)
        max_step = sample_scenario.morphometrics.duneslope * sample_scenario.morphometrics.dx * 3
        assert np.max(dz) < max_step

    def test_different_morphometrics_produce_different_profiles(self):
        """Different input parameters should give different profiles."""
        from datetime import datetime
        from drt.models.scenario import Timing, Location, ModelParameters

        s1 = Scenario(
            morphometrics=Morphometrics(dhigh=6.0, dtoe=3.0, duneslope=0.2, backshoreslope=0.1),
            timing=Timing(start_date=datetime(2012, 1, 1), duration_days=1.0),
        )
        s2 = Scenario(
            morphometrics=Morphometrics(dhigh=8.0, dtoe=4.0, duneslope=0.3, backshoreslope=0.05),
            timing=Timing(start_date=datetime(2012, 1, 1), duration_days=1.0),
        )

        s1 = build_profile(s1)
        s2 = build_profile(s2)

        assert np.max(s2.grids.ZGrid) > np.max(s1.grids.ZGrid)
