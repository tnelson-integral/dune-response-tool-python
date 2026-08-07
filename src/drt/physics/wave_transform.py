"""Wave transformation from deep water to 25m depth.

Port of the MATLAB transform_waves() function from drt_env.m.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from drt.physics.shoaling import shoal_waves
from drt.utils.geo import wrap_to_180

G = 9.81


def transform_waves(
    Hs_deepwater: NDArray[np.float64],
    Tp: NDArray[np.float64],
    D_deepwater: NDArray[np.float64],
    depth: float,
    azimuth: float,
    target_depth: float = 25.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Transform waves from deep water to a target depth (default 25m).

    Applies direction filtering (offshore waves set to zero), angle capping
    at 60 degrees, then shoaling/refraction.

    Args:
        Hs_deepwater: Deep water significant wave height (m).
        Tp: Peak wave period (s).
        D_deepwater: Deep water wave direction (degrees, nautical convention).
        depth: Depth at the source location (m, positive).
        azimuth: Shore normal azimuth (degrees).
        target_depth: Target depth for transformation (m, default 25).

    Returns:
        Tuple of (Hs_25m, L_25m, D_25m):
            Hs_25m: Shoaled wave height at target depth
            L_25m: Wavelength at target depth
            D_25m: Wave direction at target depth (relative to shore normal)
    """
    Hs_deepwater = np.asarray(Hs_deepwater, dtype=np.float64)
    Tp = np.asarray(Tp, dtype=np.float64)
    D_deepwater = np.asarray(D_deepwater, dtype=np.float64)

    # Compute local direction relative to shore normal
    local_D = np.abs(wrap_to_180(D_deepwater - azimuth))

    # Zero out offshore-directed waves (angle >= 90)
    Hs_temp = Hs_deepwater.copy()
    offshore = np.abs(local_D) >= 90
    Hs_temp[offshore] = 0.0
    local_D[offshore] = 0.0

    # Cap oblique waves at 60 degrees to avoid refraction instabilities
    max_D = 60.0
    too_oblique = np.abs(local_D) >= max_D
    local_D[too_oblique] = max_D

    # Shoal waves from source depth to target depth
    Hs_25m, L_25m, D_25m = shoal_waves(
        Hs_temp, np.abs(depth), local_D, Tp, target_depth
    )

    # Take real part only (complex values can arise from numerical edge cases)
    Hs_25m = np.real(Hs_25m)

    # Cap unreasonably large shoaled heights
    too_large = Hs_25m > 20.0
    Hs_25m[too_large] = Hs_deepwater[too_large]

    # Replace NaN with offshore values
    nan_mask = np.isnan(Hs_25m)
    Hs_25m[nan_mask] = Hs_deepwater[nan_mask]

    return Hs_25m, L_25m, D_25m
