"""Geographic utility functions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def wrap_to_180(angle: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Wrap angle(s) to [-180, 180] range. Equivalent to MATLAB wrapTo180."""
    return ((np.asarray(angle) + 180) % 360) - 180


def wrap_to_360(angle: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Wrap angle(s) to [0, 360] range. Equivalent to MATLAB wrapTo360."""
    return np.asarray(angle) % 360


def euclidean_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Simple Euclidean distance in degrees (for nearest-station lookup).

    This matches the MATLAB distAway function which uses simple Euclidean
    distance rather than haversine. Suitable for nearby station lookups.
    """
    return float(np.sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2))


def uv_to_speed_direction(
    u: NDArray[np.float64], v: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert u/v wind components to speed and meteorological direction.

    Args:
        u: East-west wind component (m/s).
        v: North-south wind component (m/s).

    Returns:
        Tuple of (wind_speed, wind_direction) where direction is in
        meteorological convention (degrees, 0=N, clockwise).
    """
    speed = np.sqrt(u**2 + v**2)
    direction = (270 - np.degrees(np.arctan2(v, u))) % 360
    return speed, direction
