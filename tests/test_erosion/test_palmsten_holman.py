"""Tests for the Palmsten & Holman 2012 erosion model."""

import numpy as np
import pytest

from drt.erosion.palmsten_holman import run_erosion, run_ph12
from drt.grid.profile import build_profile


class TestPH12:
    def test_no_erosion_below_dune_toe(self):
        """No erosion should occur when TWL is below the dune toe."""
        # Create inputs where water levels are always below dune toe
        n = 100
        xM = np.linspace(0, 100, 500)
        z = np.concatenate([
            np.linspace(0, 3, 200),
            np.linspace(3, 6, 100),
            np.full(200, 6),
        ])

        time = np.arange(n) * 3600.0  # hourly in seconds
        WL = np.zeros(n)  # water level at 0, well below dtoe of 3
        Ho = np.ones(n) * 0.5  # small waves
        Lo = np.ones(n) * 50.0
        T = np.ones(n) * 8.0

        result = run_ph12(
            xM, z, time, WL, Ho, Lo, T,
            Bo=0.1, zb_init=3.0,
            output_times=np.linspace(0, time[-1], 5),
            D50=0.35, WaveRunupFactor=1.0,
            DuneSlopeTrajectory=0.54, DuneErodibility=0.0025,
        )

        # With very low water levels and small waves, erosion should be minimal
        assert np.sum(result.dV) < 1.0

    def test_erosion_occurs_during_storm(self, sample_scenario):
        """Erosion should occur during storm conditions."""
        scenario = build_profile(sample_scenario)
        scenario = run_erosion(scenario)

        assert scenario.erosion_results is not None
        assert np.sum(scenario.erosion_results.dV) > 0
        assert len(scenario.erosion_results.TWL) == len(scenario.timing.times)

    def test_twl_bounded_by_dune_crest(self, sample_scenario):
        """TWL should never exceed the dune crest elevation."""
        scenario = build_profile(sample_scenario)
        scenario = run_erosion(scenario)

        max_z = np.max(scenario.grids.ZGrid)
        assert np.all(scenario.erosion_results.TWL <= max_z + 0.01)

    def test_output_times_populated(self, sample_scenario):
        """Profile snapshots should be saved at output times."""
        scenario = build_profile(sample_scenario)
        scenario = run_erosion(scenario)

        assert scenario.erosion_results.Z.shape[0] == len(scenario.grids.XGrid)
        assert scenario.erosion_results.zmat_times.shape[0] > 0
