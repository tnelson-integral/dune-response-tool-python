"""Palmsten and Holman (2012) dune retreat model.

Port of the MATLAB drt_erosion.m function. Implements time-stepping
dune erosion using total water level collision with the dune face.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from drt.models.scenario import ErosionResults, Scenario

G = 9.81


@dataclass
class PH12Output:
    """Raw output from the PH12 model time-stepping loop."""

    TWL: NDArray[np.float64]
    zNew: NDArray[np.float64]
    ztoe: NDArray[np.float64]
    xtoe: NDArray[np.float64]
    Nc: NDArray[np.float64]
    dV: NDArray[np.float64]
    dVResidual: NDArray[np.float64]
    dVT: NDArray[np.float64]
    zRunup: NDArray[np.float64]
    times: NDArray[np.float64]
    zmat_time: NDArray[np.float64]


def run_ph12(
    xM: NDArray[np.float64],
    z: NDArray[np.float64],
    time: NDArray[np.float64],
    WL: NDArray[np.float64],
    Ho: NDArray[np.float64],
    Lo: NDArray[np.float64],
    T: NDArray[np.float64],
    Bo: float,
    zb_init: float,
    output_times: NDArray[np.float64],
    D50: float,
    WaveRunupFactor: float,
    DuneSlopeTrajectory: float,
    DuneErodibility: float,
) -> PH12Output:
    """Run the Palmsten and Holman (2012) model for dune retreat.

    Args:
        xM: Cross-shore distance (m, origin offshore).
        z: Elevation profile (m, same size as xM).
        time: Time vector in seconds.
        WL: Water level time series (tide + surge, m).
        Ho: Wave height time series at 25m depth (m).
        Lo: Wavelength time series at 25m depth (m).
        T: Peak wave period time series (s).
        Bo: Initial beach slope.
        zb_init: Initial dune toe elevation (m).
        output_times: Times at which to save profile snapshots.
        D50: Median grain size (mm).
        WaveRunupFactor: Kd coefficient for runup enhancement on dune.
        DuneSlopeTrajectory: Btfac - slope of dune toe retreat trajectory.
        DuneErodibility: Cs - volumetric erodibility coefficient.

    Returns:
        PH12Output dataclass with all model results.
    """
    n_times = len(WL)

    # Model coefficients
    d50 = D50 / 1000.0  # mm to m
    nsigma = 2  # R2% definition
    Kd = WaveRunupFactor
    Cs = DuneErodibility
    Btfac = DuneSlopeTrajectory

    # Model initialization
    zb = np.zeros(n_times + 1)
    zb[0] = zb_init

    # Find initial dune toe position on profile
    st1 = int(np.argmin((z - zb[0]) ** 2))

    # Dune toe retreat trajectory
    Bt = Bo * Btfac
    zbT = np.full(len(xM), np.nan)
    zbT[st1:] = Bt * (xM[st1:] - xM[st1]) + zb[0]
    # Cap trajectory at profile surface
    above_profile = zbT > z
    zbT[above_profile] = z[above_profile]

    dt = time[1] - time[0]  # dt in seconds

    # Preallocate output arrays
    xToe = np.zeros(n_times)
    zTotal = np.zeros(n_times)
    etabar = np.zeros(n_times)
    sigma_s = np.zeros(n_times)
    zR = np.zeros(n_times)
    Nc_arr = np.zeros(n_times)
    dV = np.zeros(n_times)
    dVT = np.zeros(n_times)
    dVResidual = np.zeros(n_times)
    dx_arr = np.zeros(n_times)

    # Profile snapshots
    n_outputs = len(output_times)
    zNew = np.zeros((n_outputs, len(xM)))
    actual_output_times = np.zeros(n_outputs)

    st = st1
    output_num = 0

    for tt in range(n_times):
        current_output_time = output_times[min(output_num, n_outputs - 1)]

        if tt == 0:
            st = st1
        else:
            st = st + ii - 1  # noqa: F821 (ii defined in loop body)

        # Clamp st to valid range
        st = min(st, len(xM) - 2)
        st = max(st, 0)

        # Dune toe position
        xToe[tt] = xM[st]

        # Cumulative volume above the dune trajectory
        dxg = abs(xM[1] - xM[0])
        Vc = np.cumsum(dxg * (z[st:] - zbT[st:]))
        Vc = Vc - Vc[0]

        Beta = Bo

        # Stockdon (2006) wave runup
        etabar[tt] = 0.35 * Beta * np.sqrt(Ho[tt] * Lo[tt])
        sigma_s[tt] = (
            np.sqrt(Ho[tt] * Lo[tt] * (0.563 * Beta**2 + 0.0004)) / 2 * nsigma / 2
        )
        zR[tt] = 1.1 * (etabar[tt] + sigma_s[tt])

        # Total water level
        zTotal[tt] = zR[tt] * Kd + WL[tt]
        if zTotal[tt] >= np.max(z):
            zTotal[tt] = np.max(z)

        # Collision probability (normal CDF)
        p = 1 - norm.cdf(zb[tt], loc=etabar[tt] + WL[tt], scale=max(sigma_s[tt], 1e-10))

        # Number of collisions per time step
        Nc_arr[tt] = p * (dt / max(T[tt], 0.1))

        # Volume eroded
        if tt > 0:
            dV[tt] = 4.0 * Cs * (max(zTotal[tt] - zb[tt], 0)) ** 2 * Nc_arr[tt]
            dVT[tt] = dV[tt] - dVResidual[tt - 1]
        else:
            dVT[tt] = 4.0 * Cs * (max(zTotal[tt] - zb[tt], 0)) ** 2 * Nc_arr[tt]

        # Find new dune toe position
        if dVT[tt] < 0:
            ii = 1
        else:
            if len(Vc) > 1:
                ii = int(np.argmin((Vc - dVT[tt]) ** 2))
                ii = max(ii, 1)
            else:
                ii = 1

        # Lateral displacement
        if st + ii - 1 < len(xM):
            dx_arr[tt] = xM[st + ii - 1] - xToe[tt]
        else:
            dx_arr[tt] = 0.0

        # Residual volume
        if ii < len(Vc):
            dVResidual[tt] = Vc[ii] - dVT[tt]
        else:
            dVResidual[tt] = 0.0

        # Advance dune toe elevation
        zb[tt + 1] = Bt * dx_arr[tt] + zb[tt]

        # Save profile snapshot at output times
        if output_num < n_outputs and time[tt] >= current_output_time:
            profile_snapshot = np.concatenate([
                z[:st1],
                zbT[st1:st],
                z[st:]
            ]) if st > st1 else z.copy()
            # Ensure correct length
            if len(profile_snapshot) == len(xM):
                zNew[output_num, :] = profile_snapshot
            else:
                zNew[output_num, :] = z.copy()
            actual_output_times[output_num] = time[tt]
            output_num += 1

    # Trim outputs
    zbOut = zb[:n_times]
    xToe_out = xToe

    return PH12Output(
        TWL=zTotal,
        zNew=zNew[:output_num] if output_num > 0 else zNew,
        ztoe=zbOut,
        xtoe=xToe_out,
        Nc=Nc_arr,
        dV=dV,
        dVResidual=dVResidual,
        dVT=dVT,
        zRunup=zR,
        times=time,
        zmat_time=actual_output_times[:output_num] if output_num > 0 else actual_output_times,
    )


def run_erosion(scenario: Scenario) -> Scenario:
    """Run the Palmsten and Holman (2012) dune erosion model.

    This is the main entry point that wraps run_ph12 with the scenario interface.

    Args:
        scenario: Scenario with grids, environment, and model parameters populated.

    Returns:
        Scenario with erosion_results populated.
    """
    # Initialize model in PH12 conventions
    xM = scenario.grids.XGrid + np.max(np.abs(scenario.grids.XGrid))
    z = scenario.grids.ZGrid
    times = scenario.timing.times
    assert times is not None

    # Convert time to seconds from start
    time_seconds = (times - times[0]) * 24 * 60 * 60

    WL = scenario.environment.tides.wl
    Ho = scenario.environment.waves.Hs_25m
    Lo = scenario.environment.waves.L_25m
    T = scenario.environment.waves.Tp
    Bo = scenario.morphometrics.backshoreslope
    dtoe = scenario.morphometrics.dtoe

    # Model parameters
    D50 = scenario.model_parameters.d50
    WaveRunupFactor = scenario.model_parameters.WaveRunupFactor
    DuneSlopeTrajectory = scenario.model_parameters.DuneSlopeTrajectory
    DuneErodibility = scenario.model_parameters.DuneErodibility

    # Output times (10 evenly spaced)
    output_times = np.linspace(time_seconds[0], time_seconds[-1], 10)

    # Run PH12 model
    ph12 = run_ph12(
        xM, z, time_seconds, WL, Ho, Lo, T, Bo, dtoe,
        output_times, D50, WaveRunupFactor, DuneSlopeTrajectory, DuneErodibility,
    )

    # Store results
    scenario.erosion_results = ErosionResults(
        dV=ph12.dV,
        Z=ph12.zNew.T if ph12.zNew.ndim == 2 else ph12.zNew,
        TWL=ph12.TWL,
        xToe=ph12.xtoe,
        ztoe=ph12.ztoe,
        Nc=ph12.Nc,
        dVR=ph12.dVResidual,
        dVT=ph12.dVT,
        times=ph12.times,
        zmat_times=ph12.zmat_time / 86400 + times[0],
        zRunup=ph12.zRunup,
    )

    return scenario
