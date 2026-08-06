"""WaveWatch III forecast data acquisition.

Downloads wave forecast data from the NOAA CoastWatch ERDDAP server.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import requests
from numpy.typing import NDArray

from drt.physics.wave_transform import transform_waves
from drt.utils.geo import wrap_to_360
from drt.utils.retry import retry

logger = logging.getLogger(__name__)

WW3_ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
WW3_DATASET = "NWW3_Global_Best"
SRTM_DATASET = "srtm15plus"


def ww3_forecast_download(
    lat: float,
    lon: float,
    azimuth: float,
    times: NDArray[np.float64] | None = None,
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
    """Download WaveWatch III forecast wave data.

    Tries the primary location, then offsets progressively if data is NaN.

    Args:
        lat: Latitude.
        lon: Longitude.
        azimuth: Shore normal azimuth for wave transformation.
        times: Optional pre-existing time grid. If None, creates from forecast data.

    Returns:
        Tuple of (waves_dict, times_array) where times is in ordinal days.
    """
    lon360 = float(wrap_to_360(lon))

    now = datetime.utcnow()
    start_time = now.strftime("%Y-%m-%dT00:00:00Z")
    end_time = (now + timedelta(days=4)).strftime("%Y-%m-%dT00:00:00Z")

    # Try downloading, offset westward if NaN
    for offset in [0.0, 0.5, 1.0, 1.5, 2.0]:
        try:
            waves_raw = _download_ww3(start_time, end_time, lat, lon360 - offset)
            if not np.all(np.isnan(waves_raw["Hs"])):
                break
        except Exception as e:
            logger.warning("WW3 download attempt failed (offset=%.1f): %s", offset, e)
            continue
    else:
        raise RuntimeError("Failed to download WW3 forecast data after multiple attempts")

    # Get bathymetry for wave transformation
    depth = _get_bathymetry(lat, lon360)

    # Create time grid from forecast data
    forecast_times = waves_raw["time"]

    # Transform waves to 25m depth
    Hs_25m, L_25m, D_25m = transform_waves(
        waves_raw["Hs"], waves_raw["Tp"], waves_raw["Dir"],
        depth=abs(depth), azimuth=azimuth,
    )

    if times is not None:
        # Interpolate onto provided time grid
        Hs_interp = np.interp(times, forecast_times, waves_raw["Hs"])
        Tp_interp = np.interp(times, forecast_times, waves_raw["Tp"])
        D_interp = np.interp(times, forecast_times, waves_raw["Dir"])
        Hs_25m_interp = np.interp(times, forecast_times, Hs_25m)
        L_25m_interp = np.interp(times, forecast_times, L_25m)
        D_25m_interp = np.interp(times, forecast_times, D_25m)
        out_times = times
    else:
        Hs_interp = waves_raw["Hs"]
        Tp_interp = waves_raw["Tp"]
        D_interp = waves_raw["Dir"]
        Hs_25m_interp = Hs_25m
        L_25m_interp = L_25m
        D_25m_interp = D_25m
        out_times = forecast_times

    waves = {
        "Hs_deepwater": Hs_interp,
        "Tp": Tp_interp,
        "D_deepwater": D_interp,
        "Hs_25m": Hs_25m_interp,
        "L_25m": L_25m_interp,
        "D_25m": D_25m_interp,
        "depth": abs(depth),
    }

    return waves, out_times


def _download_ww3(
    start_time: str, end_time: str, lat: float, lon: float
) -> dict[str, NDArray[np.float64]]:
    """Download raw WW3 data from ERDDAP."""
    base_url = f"{WW3_ERDDAP_BASE}/{WW3_DATASET}.csv"
    params = (
        f"?Thgt[({start_time}):1:({end_time})][(0.0):1:(0.0)]"
        f"[({lat}):1:({lat})][({lon}):1:({lon})],"
        f"Tper[({start_time}):1:({end_time})][(0.0):1:(0.0)]"
        f"[({lat}):1:({lat})][({lon}):1:({lon})],"
        f"Tdir[({start_time}):1:({end_time})][(0.0):1:(0.0)]"
        f"[({lat}):1:({lat})][({lon}):1:({lon})]"
    )

    url = base_url + params
    response = retry(requests.get, url, timeout=120, max_attempts=3, delay=5.0)
    response.raise_for_status()

    # Parse CSV response (skip header rows)
    lines = response.text.strip().split("\n")
    # Skip the first two header lines
    data_lines = lines[2:]

    times_list = []
    hs_list = []
    tp_list = []
    dir_list = []

    for line in data_lines:
        parts = line.split(",")
        if len(parts) >= 6:
            try:
                dt = datetime.strptime(parts[0], "%Y-%m-%dT%H:%M:%SZ")
                time_ordinal = dt.toordinal() + dt.hour / 24 + dt.minute / 1440
                times_list.append(time_ordinal)
                hs_list.append(float(parts[3]))
                tp_list.append(float(parts[4]))
                dir_list.append(float(parts[5]))
            except (ValueError, IndexError):
                continue

    return {
        "time": np.array(times_list),
        "Hs": np.array(hs_list),
        "Tp": np.array(tp_list),
        "Dir": np.array(dir_list),
    }


def _get_bathymetry(lat: float, lon: float) -> float:
    """Get bathymetry depth from SRTM15+ via ERDDAP."""
    url = (
        f"{WW3_ERDDAP_BASE}/{SRTM_DATASET}.csv"
        f"?z[({lat}):1:({lat})][({lon}):1:({lon})]"
    )

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        lines = response.text.strip().split("\n")
        if len(lines) >= 3:
            return float(lines[2].split(",")[-1])
    except Exception as e:
        logger.warning("Bathymetry lookup failed: %s. Using default 100m.", e)

    return -100.0  # Default depth if lookup fails
