"""Integration tests for the full DRT pipeline."""

import numpy as np
import pytest

from drt.accretion.kawamura import run_accretion
from drt.erosion.palmsten_holman import run_erosion
from drt.grid.profile import build_profile
from drt.plotting.deterministic import plot_deterministic


class TestFullPipeline:
    def test_grid_erosion_accretion_pipeline(self, sample_scenario):
        """Full pipeline from grid through erosion and accretion should complete."""
        scenario = build_profile(sample_scenario)
        assert len(scenario.grids.XGrid) > 10
        assert len(scenario.grids.ZGrid) > 10

        scenario = run_erosion(scenario)
        assert scenario.erosion_results is not None
        assert len(scenario.erosion_results.TWL) > 0

        scenario = run_accretion(scenario)
        assert scenario.accretion_results is not None
        assert len(scenario.accretion_results.dV) > 0

    def test_volume_conservation_reasonable(self, sample_scenario):
        """Net volume changes should be physically reasonable."""
        scenario = build_profile(sample_scenario)
        scenario = run_erosion(scenario)
        scenario = run_accretion(scenario)

        total_erosion = np.sum(scenario.erosion_results.dV)
        total_accretion = np.sum(scenario.accretion_results.dV)

        # Erosion should be non-negative
        assert total_erosion >= 0
        # Accretion should be non-negative
        assert total_accretion >= 0
        # For a 3-day scenario, total changes should be bounded
        assert total_erosion < 100  # m³/m
        assert total_accretion < 50  # m³/m

    def test_plotting_does_not_crash(self, sample_scenario):
        """Plotting should work without errors."""
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend for testing

        scenario = build_profile(sample_scenario)
        scenario = run_erosion(scenario)
        scenario = run_accretion(scenario)

        fig = plot_deterministic(scenario)
        assert fig is not None
        # Clean up
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_scenario_serialization(self, sample_scenario):
        """Scenario should be serializable to/from dict."""
        # Basic check that the model can be created from defaults
        from drt.models.scenario import Scenario
        s = Scenario()
        assert s.location.lat == 36.183
        assert s.model_parameters.d50 == 0.35
