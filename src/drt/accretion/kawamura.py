"""Kawamura (1951) aeolian sediment transport with Delgado-Fernandez (2011) fetch limitation.

Port of the MATLAB drt_accretion.m function.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from drt.models.scenario import AccretionResults, Scenario
from drt.utils.interpolation import linterp

G = 9.81
AIR_DENSITY = 1.225  # kg/m^3
SEDIMENT_DENSITY = 2650  # kg/m^3
VON_KARMAN = 0.4
MEASUREMENT_HEIGHT = 10.0  # m (assumed wind measurement elevation)
MOISTURE_COEFF = 1.87  # for typical sands
POROSITY = 0.4


def compute_shear_velocity(
    wind_speed: NDArray[np.float64], d50_m: float
) -> NDArray[np.float64]:
    """Compute shear velocity from wind speed using log-law profile.

    Args:
        wind_speed: Wind speed at measurement height (m/s).
        d50_m: Median grain size (m).

    Returns:
        Shear velocity (m/s).
    """
    zo = 2 * d50_m / 30
    return wind_speed * VON_KARMAN / np.log(MEASUREMENT_HEIGHT / zo)


def compute_threshold_shear_velocity(d50_m: float, moisture: float = 0.0) -> float:
    """Compute threshold shear velocity for sediment motion.

    Args:
        d50_m: Median grain size (m).
        moisture: Moisture content (fraction, default 0).

    Returns:
        Threshold shear velocity (m/s).
    """
    return 0.1 * np.sqrt(
        G * d50_m * (SEDIMENT_DENSITY / AIR_DENSITY) * (1 + MOISTURE_COEFF * moisture)
    )


def kawamura_transport(
    ustar: NDArray[np.float64],
    ustar_thresh: float,
    Ck: float,
) -> NDArray[np.float64]:
    """Compute sediment transport using Kawamura (1951) equation.

    Q = Ck * (pa/g) * (ustar - ustar_thresh) * (ustar + ustar_thresh)^2

    Args:
        ustar: Shear velocity array (m/s).
        ustar_thresh: Threshold shear velocity (m/s).
        Ck: Transport coefficient.

    Returns:
        Mass transport rate (kg/m/s). Negative values set to zero.
    """
    Q = Ck * (AIR_DENSITY / G) * (ustar - ustar_thresh) * (ustar + ustar_thresh) ** 2
    Q[Q < 0] = 0.0
    return Q


def fetch_limitation(
    Q: NDArray[np.float64],
    wind_speed: NDArray[np.float64],
    wind_dir_relative: NDArray[np.float64],
    beach_width: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply Delgado-Fernandez (2011) fetch limitation to transport.

    Args:
        Q: Unrestricted mass transport rate (kg/m/s).
        wind_speed: Wind speed (m/s).
        wind_dir_relative: Wind direction relative to shore normal (degrees).
        beach_width: Available beach width (m).

    Returns:
        Fetch-limited transport rate (kg/m/s).
    """
    # Critical fetch length
    Fc = 4.38 * wind_speed - 8.23

    # Actual fetch based on beach width and wind angle
    F = beach_width * np.tan(np.radians(np.abs(wind_dir_relative)))
    F[F < 0] = 0.0
    F[np.isinf(F)] = 1000.0

    # Apply fetch limitation where F < Fc
    Qtot = Q.copy()
    fetch_limited = F < Fc
    Qtot[fetch_limited] = Q[fetch_limited] * np.sin(
        (np.pi / 2) * F[fetch_limited] / Fc[fetch_limited]
    )
    Qtot[Qtot < 0] = 0.0

    # Directional component (flux perpendicular to dune line)
    Qtot = Qtot * np.cos(np.radians(np.abs(wind_dir_relative)))
    Qtot[Qtot < 0] = 0.0

    return Qtot


def run_accretion(scenario: Scenario) -> Scenario:
    """Run the aeolian sediment transport model.

    Calculates wind-blown sediment flux into coastal dunes using Kawamura (1951)
    with Delgado-Fernandez (2011) fetch limitation.

    Args:
        scenario: Scenario with erosion results, grids, and environment populated.

    Returns:
        Scenario with accretion_results populated.
    """
    assert scenario.erosion_results is not None

    twl = scenario.erosion_results.TWL
    xprof = scenario.grids.XGrid
    zprof = scenario.grids.ZGrid
    dtoe = scenario.morphometrics.dtoe
    azimuth = scenario.morphometrics.azimuth

    # Find dune crest position
    imax = int(np.nanargmax(zprof))

    # Find x-position of dune toe on seaward face
    xtoe = float(linterp(zprof[:imax + 1], xprof[:imax + 1], dtoe))

    # Wind direction relative to shore normal
    wind_speed = scenario.environment.winds.windSpeed
    wind_dir = scenario.environment.winds.windDirection - azimuth

    # Grain size
    D50_m = scenario.model_parameters.d50 / 1000.0

    # Compute shear velocities
    ustar = compute_shear_velocity(wind_speed, D50_m)
    ustar_thresh = compute_threshold_shear_velocity(D50_m)

    # Kawamura transport
    Ck = scenario.model_parameters.AeolianTransportCoefficient
    Q = kawamura_transport(ustar, ustar_thresh, Ck)

    # Compute beach width for fetch limitation
    maxval = float(np.nanmax(zprof))
    minval = float(np.nanmin(zprof))
    beach_width = np.zeros(len(twl))

    for itime in range(len(twl)):
        if minval < twl[itime] < maxval:
            xwl = float(linterp(zprof[:imax + 1], xprof[:imax + 1], twl[itime]))
            beach_width[itime] = xtoe - xwl
        elif twl[itime] <= minval:
            beach_width[itime] = 100.0  # wide beach when TWL below profile
        else:
            beach_width[itime] = 0.0

    beach_width[beach_width < 0] = 0.0

    # Apply fetch limitation
    Qtot = fetch_limitation(Q, wind_speed, wind_dir, beach_width)

    # Convert to volume flux (m^3/m per time step)
    dt_seconds = scenario.timing.dt * 3600
    Qtot_m3m_dt = (Qtot / SEDIMENT_DENSITY) * dt_seconds / (1 - POROSITY)

    scenario.accretion_results = AccretionResults(dV=Qtot_m3m_dt)

    return scenario
