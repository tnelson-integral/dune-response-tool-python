"""Deterministic run plotting.

Port of MATLAB drt_plotting.m - creates a 6-panel figure showing model results.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from drt.models.scenario import Scenario
from drt.utils.interpolation import linterp


def _ordinal_to_datetime(ordinal_arr: np.ndarray) -> list[datetime]:
    """Convert array of ordinal day values to datetime objects."""
    result = []
    for o in ordinal_arr:
        day = int(o)
        frac = o - day
        dt = datetime.fromordinal(day) + timedelta(days=frac)
        result.append(dt)
    return result


def plot_deterministic(scenario: Scenario) -> Figure:
    """Create a 6-panel figure showing deterministic model results.

    Panels:
    1. Wind speed and direction (dual axis)
    2. Wave height and direction (dual axis)
    3. Water levels (SWL, TWL, dune toe/crest references)
    4-5. Cross-shore profile evolution
    6. Cumulative volume change (erosion, accretion, net)

    Args:
        scenario: Completed scenario with all results.

    Returns:
        Matplotlib Figure object.
    """
    assert scenario.erosion_results is not None
    assert scenario.accretion_results is not None
    assert scenario.timing.times is not None

    times = _ordinal_to_datetime(scenario.timing.times)
    dtoe = scenario.morphometrics.dtoe
    dhigh = scenario.morphometrics.dhigh

    fig = plt.figure(figsize=(16, 10))

    # Panel 1: Winds
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.plot(times, scenario.environment.winds.windSpeed, "k-", linewidth=2)
    ax1.set_ylabel("Wind Speed (m/s)")
    ax1.set_title("Winds")
    ax1.grid(True, alpha=0.3)
    ax1r = ax1.twinx()
    ax1r.plot(
        times, scenario.environment.winds.windDirection, ".",
        color="0.5", markersize=4,
    )
    ax1r.set_ylabel("Wind Direction (°)")
    ax1r.set_ylim(0, 360)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # Panel 2: Waves
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(times, scenario.environment.waves.Hs_deepwater, "k-", linewidth=2)
    ax2.set_ylabel("H$_s$ (m)")
    ax2.set_title("Waves")
    ax2.grid(True, alpha=0.3)
    ax2r = ax2.twinx()
    ax2r.plot(
        times, scenario.environment.waves.D_deepwater, ".",
        color="0.5", markersize=4,
    )
    ax2r.set_ylabel("Wave Direction (°)")
    ax2r.set_ylim(0, 360)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # Panel 3: Water Levels
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(times, scenario.environment.tides.wl, color="0.5", linewidth=2, label="SWL")
    ax3.plot(times, scenario.erosion_results.TWL, "k", linewidth=2, label="TWL")
    ax3.axhline(dtoe, linestyle="--", color=(0.9, 0.3, 0.3), linewidth=1.5)
    ax3.axhline(dhigh, linestyle="--", color=(0.3, 0.1, 0.1), linewidth=1.5)
    ax3.set_ylabel("SWL & TWL (m)")
    ax3.set_title("Water Levels")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # Panels 4-5: Profile Evolution
    ax4 = fig.add_subplot(2, 3, (4, 5))
    Z = scenario.erosion_results.Z
    zmat_times = scenario.erosion_results.zmat_times
    n_profiles = Z.shape[1] if Z.ndim == 2 else 0
    cmap = plt.cm.viridis(np.linspace(0, 1, max(n_profiles, 1)))

    if n_profiles > 0:
        for i in range(n_profiles):
            ax4.plot(
                scenario.grids.XGrid, Z[:, i], "-",
                color=cmap[i], linewidth=2,
            )

    ax4.axhline(dtoe, linestyle="--", color=(0.9, 0.3, 0.3), linewidth=1.5)
    ax4.axhline(dhigh, linestyle="--", color=(0.3, 0.1, 0.1), linewidth=1.5)
    ax4.set_ylabel("Z (m, NAVD)")
    ax4.set_xlabel("Cross-Shore Distance (m)")
    ax4.set_title("Dune Profile Change (Erosion Only)")
    ax4.grid(True, alpha=0.3)

    # Traffic light assessment
    cumDV_erosion = -np.cumsum(scenario.erosion_results.dV)
    cumDV_accretion = np.cumsum(scenario.accretion_results.dV)
    cumDV_net = cumDV_accretion + cumDV_erosion

    if cumDV_net[-1] > -0.5:
        col = (0.2, 0.9, 0.2, 0.075)
        tex = "No or Minimal Net Dune Erosion Predicted"
    elif cumDV_net[-1] > -5:
        col = (1, 0, 1, 0.075)
        tex = "Minor Dune Erosion Predicted"
    else:
        col = (1, 0, 0, 0.075)
        tex = "Substantial Dune Erosion Predicted"

    xlims = ax4.get_xlim()
    ylims = ax4.get_ylim()
    ax4.axvspan(xlims[0], xlims[1], color=col[:3], alpha=col[3])
    ax4.text(
        xlims[0] + (xlims[1] - xlims[0]) * 0.5,
        ylims[0] + (ylims[1] - ylims[0]) * 0.08,
        tex, fontweight="bold", color=col[:3], ha="center",
    )

    # Panel 6: Volume Change
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(times, cumDV_erosion, "b-", linewidth=2, label="Erosion (Waves)")
    ax6.plot(times, cumDV_accretion, "r-", linewidth=2, label="Accretion (Winds)")
    ax6.plot(times, cumDV_net, "k--", linewidth=3, label="Net")
    ax6.set_ylabel("ΔV$_{dune}$ (m³/m)")
    ax6.set_title("Dune Volume Change")
    ax6.grid(True, alpha=0.3)
    ax6.legend(loc="best", fontsize=8)
    ax6.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    plt.tight_layout()
    return fig
