"""GFS (Global Forecast System) wind data acquisition.

Downloads wind forecast data from NOAA CoastWatch ERDDAP.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import requests
from numpy.typing import NDArray

from drt.utils.geo import uv_to_speed_direction, wrap_to_360
from drt.utils.retry import retry

logger = logging.getLogger(__name__)

GFS_ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
GFS_DATASET = "NCEP_Global_Best"


def gfs_forecast_download(
    lat: float,
    lon: float,
    times: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Download GFS forecast wind data.

    Downloads u and v wind components and converts to speed/direction.

    Args:
        lat: Latitude.
        lon: Longitude.
        times: Model time grid (ordinal days) to interpolate onto.

    Returns:
        Dict with 'windSpeed' and 'windDirection' arrays.
    """
    lon360 = float(wrap_to_360(lon))

    now = datetime.utcnow()
    start_time = now.strftime("%Y-%m-%dT00:00:00Z")
    end_time = (now + timedelta(days=4)).strftime("%Y-%m-%dT00:00:00Z")

    base_url = f"{GFS_ERDDAP_BASE}/{GFS_DATASET}.csv"
    params = (
        f"?ugrd10m[({start_time}):1:({end_time})]"
        f"[({lat}):1:({lat})][({lon360}):1:({lon360})],"
        f"vgrd10m[({start_time}):1:({end_time})]"
        f"[({lat}):1:({lat})][({lon360}):1:({lon360})]"
    )

    url = base_url + params
    logger.info("Downloading GFS winds from ERDDAP")

    try:
        response = retry(requests.get, url, timeout=120, max_attempts=3, delay=5.0)
        response.raise_for_status()
    except Exception as e:
        logger.error("GFS download failed: %s", e)
        raise RuntimeError(f"Failed to download GFS wind data: {e}") from e

    # Parse CSV response
    lines = response.text.strip().split("\n")
    data_lines = lines[2:]  # Skip header rows

    gfs_times = []
    u_list = []
    v_list = []

    for line in data_lines:
        parts = line.split(",")
        if len(parts) >= 4:
            try:
                dt = datetime.strptime(parts[0], "%Y-%m-%dT%H:%M:%SZ")
                time_ordinal = dt.toordinal() + dt.hour / 24 + dt.minute / 1440
                gfs_times.append(time_ordinal)
                u_list.append(float(parts[2]))
                v_list.append(float(parts[3]))
            except (ValueError, IndexError):
                continue

    if not gfs_times:
        raise RuntimeError("No GFS wind data parsed from response")

    gfs_times_arr = np.array(gfs_times)
    u_arr = np.array(u_list)
    v_arr = np.array(v_list)

    # Convert to speed and direction
    speed, direction = uv_to_speed_direction(u_arr, v_arr)

    # Interpolate onto model time grid
    speed_interp = np.interp(times, gfs_times_arr, speed)
    direction_interp = np.interp(times, gfs_times_arr, direction)

    return {
        "windSpeed": speed_interp,
        "windDirection": direction_interp,
    }
