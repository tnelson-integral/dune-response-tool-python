"""Shared test fixtures."""

import numpy as np
import pytest

from drt.models.scenario import (
    EnvironmentData,
    GridData,
    Location,
    ModelParameters,
    Morphometrics,
    Scenario,
    TideData,
    Timing,
    WaveData,
    WindData,
)
from drt.models.enums import ScenarioType


@pytest.fixture
def default_morphometrics():
    return Morphometrics(
        dhigh=6.0, dtoe=3.0, duneslope=0.2,
        backshoreslope=0.1, azimuth=70.0,
    )


@pytest.fixture
def default_model_params():
    return ModelParameters()


@pytest.fixture
def sample_scenario(default_morphometrics, default_model_params):
    """Create a minimal scenario for testing the core models."""
    from datetime import datetime

    timing = Timing(
        start_date=datetime(2012, 10, 25),
        duration_days=3.0,
        dt=1.0,
    )

    n_times = len(timing.times)

    # Synthetic wave data (strong storm - TWL must exceed dune toe)
    np.random.seed(42)
    Hs = 4.0 + np.sin(np.linspace(0, 2 * np.pi, n_times)) * 2.0
    Tp = 12.0 + np.sin(np.linspace(0, 2 * np.pi, n_times)) * 2
    D = 70.0 + np.random.randn(n_times) * 10
    Lo = 9.81 * Tp**2 / (2 * np.pi)

    # Synthetic tides (storm surge on top of tides)
    wl = 1.5 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, n_times))

    # Synthetic winds
    ws = 8.0 + np.random.randn(n_times) * 2
    wd = np.full(n_times, 60.0) + np.random.randn(n_times) * 20

    scenario = Scenario(
        location=Location(lat=36.183, lon=-75.75),
        timing=timing,
        scenario_type=ScenarioType.HINDCAST,
        morphometrics=default_morphometrics,
        model_parameters=default_model_params,
        environment=EnvironmentData(
            waves=WaveData(
                Hs_deepwater=Hs,
                Tp=Tp,
                D_deepwater=D,
                Hs_25m=Hs * 0.9,
                L_25m=Lo,
                D_25m=D - 70,
            ),
            winds=WindData(windSpeed=ws, windDirection=wd),
            tides=TideData(wl=wl),
        ),
    )

    return scenario
