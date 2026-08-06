"""Pydantic data models for the Dune Response Tool scenario structure."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from drt.models.enums import ScenarioType


class Location(BaseModel):
    lat: float = Field(default=36.183, ge=-90, le=90)
    lon: float = Field(default=-75.75, ge=-180, le=180)


class Timing(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    start_date: datetime = Field(default_factory=lambda: datetime(2012, 10, 25))
    end_date: datetime | None = None
    dt: float = Field(default=1.0, description="Time step in hours")
    duration_days: float = Field(default=7.0, gt=0)
    times: NDArray[np.float64] | None = None

    def model_post_init(self, __context: object) -> None:
        from datetime import timedelta

        if self.end_date is None:
            self.end_date = self.start_date + timedelta(days=self.duration_days)
        total_hours = (self.end_date - self.start_date).total_seconds() / 3600
        n_steps = int(total_hours / self.dt) + 1
        start_ordinal = self.start_date.toordinal() + (
            self.start_date.hour + self.start_date.minute / 60
        ) / 24
        end_ordinal = self.end_date.toordinal() + (
            self.end_date.hour + self.end_date.minute / 60
        ) / 24
        self.times = np.linspace(start_ordinal, end_ordinal, n_steps)


class Morphometrics(BaseModel):
    dhigh: float = Field(default=6.0, description="Dune crest elevation (m, NAVD)")
    dtoe: float = Field(default=3.0, description="Dune toe elevation (m, NAVD)")
    duneslope: float = Field(default=0.2, description="Dune face slope (m/m)")
    backshoreslope: float = Field(default=0.1, description="Beach slope (m/m)")
    azimuth: float = Field(default=70.0, description="Shore normal azimuth (degrees)")
    dunewidth: float = Field(default=10.0, description="Dune crest width (m)")
    dx: float = Field(default=0.1, description="Grid spacing (m)")
    smoothlev: int = Field(default=10, description="Gaussian smoothing window size")
    shore: float = Field(default=0.0, description="Shore elevation (m)")


class ModelParameters(BaseModel):
    d50: float = Field(default=0.35, description="Median grain size (mm)")
    WaveRunupFactor: float = Field(default=1.26, description="Wave runup coefficient Kd")
    DuneSlopeTrajectory: float = Field(default=0.54, description="Dune retreat trajectory Btfac")
    DuneErodibility: float = Field(default=0.0025, description="Dune erodibility Cs")
    AeolianTransportCoefficient: float = Field(
        default=2.78, description="Kawamura transport coefficient Ck"
    )


class WaveData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    Hs_deepwater: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    Tp: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    D_deepwater: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    Hs_25m: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    L_25m: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    D_25m: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    depth: float = 25.0


class WindData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    windSpeed: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    windDirection: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))


class TideData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    wl: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    pwl: NDArray[np.float64] | None = None
    surge: NDArray[np.float64] | None = None


class GridData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    XGrid: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    ZGrid: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))


class ErosionResults(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    dV: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    Z: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    TWL: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    xToe: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    ztoe: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    Nc: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    dVR: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    dVT: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    times: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    zmat_times: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))
    zRunup: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))


class AccretionResults(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    dV: NDArray[np.float64] = Field(default_factory=lambda: np.array([]))


class EnvironmentData(BaseModel):
    waves: WaveData = Field(default_factory=WaveData)
    winds: WindData = Field(default_factory=WindData)
    tides: TideData = Field(default_factory=TideData)


class Scenario(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    location: Location = Field(default_factory=Location)
    timing: Timing = Field(default_factory=Timing)
    scenario_type: ScenarioType = ScenarioType.HINDCAST
    morphometrics: Morphometrics = Field(default_factory=Morphometrics)
    model_parameters: ModelParameters = Field(default_factory=ModelParameters)
    environment: EnvironmentData = Field(default_factory=EnvironmentData)
    grids: GridData = Field(default_factory=GridData)
    erosion_results: ErosionResults | None = None
    accretion_results: AccretionResults | None = None
