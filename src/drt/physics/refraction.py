"""Snell's law for wave refraction over straight parallel contours.

Port of the MATLAB snells() function from drt_env.m.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from drt.physics.dispersion import dispersion


def snells(
    alpha0: float | NDArray[np.float64],
    h0: float | NDArray[np.float64],
    T: float | NDArray[np.float64],
    d: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply Snell's law for wave refraction over parallel contours.

    Args:
        alpha0: Initial wave angle relative to shore normal (degrees).
        h0: Initial water depth (m).
        T: Wave period (s).
        d: Target depth(s) (m).

    Returns:
        Wave angle at target depth (degrees).
    """
    alpha0 = np.atleast_1d(np.asarray(alpha0, dtype=np.float64))
    h0 = np.atleast_1d(np.asarray(h0, dtype=np.float64))
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    d = np.atleast_1d(np.asarray(d, dtype=np.float64))

    omega = 2 * np.pi / T

    k0, _, _ = dispersion(omega, h0)
    c0 = omega / k0

    k, _, _ = dispersion(omega, d)
    c = omega / k

    alpha = np.real(np.degrees(np.arcsin(np.sin(np.radians(alpha0)) * c / c0)))

    return alpha
