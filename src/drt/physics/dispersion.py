"""Linear wave dispersion relation solver.

Solves omega^2 = g*k*tanh(k*h) for wavenumber k using Newton-Raphson iteration.
Port of the MATLAB dispersion() function from drt_env.m.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

G = 9.81  # gravitational acceleration (m/s^2)


def dispersion(
    omega: float | NDArray[np.float64],
    h: float | NDArray[np.float64],
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Solve the linear wave dispersion relation.

    Given angular frequency omega = 2*pi/T and water depth h,
    solves for wavenumber k = 2*pi/L using Newton-Raphson.

    Args:
        omega: Angular frequency (rad/s). Scalar or array.
        h: Water depth (m). Scalar or array (same shape as omega).
        tol: Convergence tolerance.

    Returns:
        Tuple of (k, n, c):
            k: Wavenumber (rad/m)
            n: Group-to-phase speed ratio
            c: Phase speed (m/s)
    """
    omega = np.atleast_1d(np.asarray(omega, dtype=np.float64))
    h = np.atleast_1d(np.asarray(h, dtype=np.float64))

    # Handle zero/negative depths
    invalid = h <= 0
    h_work = np.where(invalid, 1.0, h)

    # Initial guess: deep water approximation
    k = omega / np.sqrt(G * h_work)

    # Newton-Raphson iteration
    max_iter = 100
    for _ in range(max_iter):
        f = omega**2 - G * k * np.tanh(k * h_work)
        if np.max(np.abs(f)) < tol:
            break
        # Derivative: df/dk = -g*tanh(k*h) - g*k*h*sech^2(k*h)
        df = -G * np.tanh(k * h_work) - G * k * h_work / np.cosh(k * h_work) ** 2
        k = k - f / df

    # Phase speed
    c = omega / k

    # Group-to-phase speed ratio
    n = 0.5 * (1 + (2 * k * h_work) / np.sinh(2 * k * h_work))

    # Apply invalid depth corrections
    k = np.where(invalid, 1e10, k)
    n = np.where(invalid, 1.0, n)
    c = np.where(invalid, 0.0, c)

    return k, n, c
