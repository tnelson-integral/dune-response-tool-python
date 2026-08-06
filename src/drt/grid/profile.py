"""1D cross-shore profile construction.

Port of the MATLAB drt_grid.m function.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from drt.models.scenario import Scenario


def build_profile(scenario: Scenario) -> Scenario:
    """Build a synthetic 1D cross-shore beach/dune profile from morphometric parameters.

    Constructs the profile from four segments:
    1. Back-dune slope rising to dune crest
    2. Flat dune crest (dunewidth)
    3. Dune face descending at duneslope to dune toe
    4. Beach descending at backshoreslope to shore elevation

    The profile is smoothed with a Gaussian filter and oriented with the
    offshore end at x=0.

    Args:
        scenario: Scenario with morphometrics populated.

    Returns:
        Scenario with grids.XGrid and grids.ZGrid populated.
    """
    m = scenario.morphometrics
    dx = m.dx
    dunewidth = m.dunewidth

    # Number of dune crest grid points
    numdune = round(dunewidth / dx)

    # Back-dune slope: from (dhigh-0.5) up to dhigh
    z_backdune_slope = np.arange(m.dhigh - 0.5, m.dhigh + dx * 0.5, m.duneslope * dx)
    if len(z_backdune_slope) == 0:
        z_backdune_slope = np.array([m.dhigh - 0.5])

    # Flat dune crest
    z_dune_crest = np.full(numdune, m.dhigh)

    # Dune face: from dhigh down to dtoe
    z_dune_face = np.arange(m.dhigh, m.dtoe - dx * 0.5, -(m.duneslope * dx))
    if len(z_dune_face) == 0:
        z_dune_face = np.array([m.dhigh, m.dtoe])

    # Beach: from dtoe down to shore elevation
    z_beach = np.arange(m.dtoe, m.shore - dx * 0.5, -(m.backshoreslope * dx))
    if len(z_beach) == 0:
        z_beach = np.array([m.dtoe, m.shore])

    # Combine all segments
    z_all = np.concatenate([z_backdune_slope, z_dune_crest, z_dune_face, z_beach])

    # Flip so offshore is at index 0
    z_all = np.flip(z_all)

    # Gaussian smoothing (MATLAB smoothdata 'gaussian' with window N uses sigma ~ N/6)
    sigma = m.smoothlev / 6.0
    z_all = gaussian_filter1d(z_all, sigma=sigma)

    # Create cross-shore distance grid
    n_pts = len(z_all)
    x_grid = np.arange(n_pts) * abs(dx)
    # Flip and negate so x increases landward from offshore
    x_grid = np.flip(-x_grid)

    # Store as 1D arrays
    scenario.grids.XGrid = x_grid
    scenario.grids.ZGrid = z_all

    return scenario
