"""Wave shoaling with refraction.

Port of the MATLAB shoal_waves() function from drt_env.m.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from drt.physics.dispersion import dispersion
from drt.physics.refraction import snells


def shoal_waves(
    H0: float | NDArray[np.float64],
    h0: float | NDArray[np.float64],
    alpha0: float | NDArray[np.float64],
    T: float | NDArray[np.float64],
    h1: float | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Shoal surface gravity waves to a different water depth.

    Args:
        H0: Wave height at initial depth (m).
        h0: Initial water depth (m).
        alpha0: Wave angle at initial depth relative to shore normal (degrees).
        T: Wave period (s).
        h1: Target water depth (m).

    Returns:
        Tuple of (H1, L1, alpha1):
            H1: Shoaled wave height (m)
            L1: Wavelength at target depth (m)
            alpha1: Wave angle at target depth (degrees)
    """
    H0 = np.atleast_1d(np.asarray(H0, dtype=np.float64))
    h0 = np.atleast_1d(np.asarray(h0, dtype=np.float64))
    alpha0 = np.atleast_1d(np.asarray(alpha0, dtype=np.float64))
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    h1 = np.atleast_1d(np.asarray(h1, dtype=np.float64))

    omega = 2 * np.pi / T

    # Refracted angle at target depth
    alpha1 = snells(alpha0, h0, T, h1)

    # Dispersion at both depths
    _, n0, c0 = dispersion(omega, h0)
    k1, n1, c1 = dispersion(omega, h1)
    L1 = 2 * np.pi / k1

    # Shoaled wave height (energy conservation + refraction)
    H1 = H0 * np.sqrt((c0 * n0) / (c1 * n1)) * np.sqrt(
        np.cos(np.radians(alpha0)) / np.cos(np.radians(alpha1))
    )

    return H1, L1, alpha1
