"""ESTOFS (Extratropical Storm Surge) forecast data acquisition.

Downloads storm surge forecasts from NOAA NOMADS OpenDAP.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from drt.utils.retry import retry

logger = logging.getLogger(__name__)

ESTOFS_BASE = "https://nomads.ncep.noaa.gov/dods/estofs"


def download_estofs(
    lat: float,
    lon: float,
    region: str,
    times: NDArray[np.float64],
    tides_wl: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Download ESTOFS storm surge forecast and add to water levels.

    Args:
        lat: Latitude.
        lon: Longitude.
        region: Coast region ('Atlantic', 'Pacific', 'GulfOfMexico').
        times: Model time grid (ordinal days).
        tides_wl: Existing tide water levels to add surge to.

    Returns:
        Dict with 'wl' (tides + surge) and 'surge' arrays.
    """
    estofs_zone = "east" if region != "Pacific" else "west"

    now = datetime.utcnow()
    datestring = now.strftime("%Y%m%d")

    # Try different model run times (18z, 12z, 06z, 00z)
    for cycle in ["18", "12", "06", "00"]:
        url = f"{ESTOFS_BASE}/estofs_{estofs_zone}.{datestring}/estofs_{estofs_zone}_{datestring}_{cycle}z"
        try:
            surge = _try_download_estofs(url, lat, lon, times)
            if surge is not None:
                wl = tides_wl + surge
                return {"wl": wl, "surge": surge}
        except Exception as e:
            logger.debug("ESTOFS cycle %s failed: %s", cycle, e)
            continue

    logger.warning("All ESTOFS download attempts failed. Using zero surge.")
    return {"wl": tides_wl, "surge": np.zeros_like(tides_wl)}


def _try_download_estofs(
    url: str,
    lat: float,
    lon: float,
    times: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Attempt to download ESTOFS data from a specific URL."""
    try:
        ds = retry(xr.open_dataset, url, engine="netcdf4", max_attempts=3, delay=5.0)

        # Find nearest grid point
        if "lat" in ds.dims and "lon" in ds.dims:
            surge_data = ds["zeta"].sel(lat=lat, lon=lon, method="nearest")
        else:
            # Unstructured grid - find nearest node
            lats = ds["lat"].values
            lons = ds["lon"].values
            distances = np.sqrt((lats - lat) ** 2 + (lons - lon) ** 2)
            inearest = int(np.argmin(distances))
            surge_data = ds["zeta"][:, inearest]

        surge_time = ds["time"].values
        epoch = np.datetime64("1970-01-01")
        surge_time_days = (surge_time - epoch) / np.timedelta64(1, "D") + 719163

        surge_values = surge_data.values.astype(np.float64).ravel()

        ds.close()

        # Check for valid data
        if np.all(np.isnan(surge_values)):
            return None

        # Interpolate onto model time grid
        valid = ~np.isnan(surge_values)
        if np.sum(valid) < 2:
            return None

        surge_interp = np.interp(
            times,
            surge_time_days[valid],
            surge_values[valid],
            left=0.0,
            right=0.0,
        )

        return surge_interp

    except Exception:
        return None
