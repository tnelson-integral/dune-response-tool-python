"""Interpolation utilities equivalent to MATLAB's interp1gap and linterp."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d


def interp1gap(
    x: NDArray[np.float64],
    v: NDArray[np.float64],
    xq: NDArray[np.float64],
    maxgap: float = np.inf,
    method: str = "linear",
    interpval: float = np.nan,
) -> NDArray[np.float64]:
    """Interpolate with gap awareness - NaN out values where gaps exceed maxgap.

    Port of Chad Greene's interp1gap.m (BSD license).

    Args:
        x: Independent variable (must be monotonic).
        v: Dependent variable (same length as x, may contain NaN).
        xq: Query points to interpolate at.
        maxgap: Maximum gap size in x units. Interpolated values within
            gaps larger than this are replaced with interpval.
        method: Interpolation method ('linear', 'nearest', 'cubic').
        interpval: Value to use where gaps exceed maxgap.

    Returns:
        Interpolated values at xq points.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    v = np.asarray(v, dtype=np.float64).ravel()
    xq = np.asarray(xq, dtype=np.float64).ravel()

    valid = ~np.isnan(v)
    x_clean = x[valid]
    v_clean = v[valid]

    if len(x_clean) < 2:
        return np.full_like(xq, np.nan)

    kind_map = {"linear": "linear", "nearest": "nearest", "cubic": "cubic", "pchip": "cubic"}
    kind = kind_map.get(method, "linear")

    f = interp1d(x_clean, v_clean, kind=kind, bounds_error=False, fill_value=np.nan)
    vq = f(xq)

    if not np.isinf(maxgap):
        x_gap = np.abs(np.diff(x_clean))
        large_gap_indices = np.where(x_gap > maxgap)[0]

        for idx in large_gap_indices:
            gap_start = x_clean[idx]
            gap_end = x_clean[idx + 1]
            lo, hi = min(gap_start, gap_end), max(gap_start, gap_end)
            mask = (xq > lo) & (xq < hi)
            vq[mask] = interpval

    return vq


def linterp(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    xx: float | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Simple linear interpolation (equivalent to MATLAB's custom linterp).

    Assumes x is monotonically ordered. For a single query point,
    returns a scalar. For array input, returns an array.

    Args:
        x: Independent variable array (monotonic).
        y: Dependent variable array (same length as x).
        xx: Query point(s).

    Returns:
        Interpolated value(s).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()

    scalar_input = np.isscalar(xx)
    xx_arr = np.atleast_1d(np.asarray(xx, dtype=np.float64))

    result = np.interp(xx_arr, x, y)

    if scalar_input:
        return float(result[0])
    return result
