"""NOAA tides data acquisition.

Downloads verified and predicted water level data from NOAA
Tides and Currents services.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import requests
from numpy.typing import NDArray

from drt.environment.stations import NOAAStation
from drt.utils.interpolation import interp1gap
from drt.utils.retry import retry

logger = logging.getLogger(__name__)

NOAA_API_BASE = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def noaa_download_tides(
    station: NOAAStation,
    start_date: datetime,
    end_date: datetime,
    times: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Download verified water level data from NOAA Tides and Currents.

    Falls back to predictions if verified data is unavailable.

    Args:
        station: NOAA station info.
        start_date: Start date.
        end_date: End date.
        times: Model time grid (ordinal days).

    Returns:
        Dict with 'wl' key containing interpolated water levels.
    """
    try:
        wl = _download_verified(station.station_id, start_date, end_date, times)
        return {"wl": wl}
    except Exception as e:
        logger.warning("Verified tide download failed: %s. Using predictions.", e)
        wl = _download_predictions(station.station_id, start_date, end_date, times)
        return {"wl": wl}


def noaa_download_predictions(
    station: NOAAStation,
    start_date: datetime,
    end_date: datetime,
    times: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Download predicted water levels from NOAA.

    Args:
        station: NOAA station info.
        start_date: Start date.
        end_date: End date.
        times: Model time grid (ordinal days).

    Returns:
        Dict with 'wl' key containing interpolated predictions.
    """
    wl = _download_predictions(station.station_id, start_date, end_date, times)
    return {"wl": wl}


def _download_verified(
    station_id: int,
    start_date: datetime,
    end_date: datetime,
    times: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Download verified hourly water levels from NOAA API."""
    params = {
        "begin_date": start_date.strftime("%Y%m%d"),
        "end_date": end_date.strftime("%Y%m%d"),
        "station": str(station_id),
        "product": "hourly_height",
        "datum": "NAVD",
        "units": "metric",
        "time_zone": "gmt",
        "format": "json",
        "application": "dune_response_tool",
    }

    response = retry(
        requests.get, NOAA_API_BASE, params=params, timeout=120,
        max_attempts=3, delay=5.0,
    )
    response.raise_for_status()
    data = response.json()

    if "error" in data:
        raise RuntimeError(f"NOAA API error: {data['error']['message']}")

    if "data" not in data or len(data["data"]) == 0:
        raise RuntimeError("No verified tide data available for this period")

    # Parse timestamps and water levels
    noaa_times = []
    noaa_wl = []
    for record in data["data"]:
        dt = datetime.strptime(record["t"], "%Y-%m-%d %H:%M")
        ordinal = dt.toordinal() + dt.hour / 24 + dt.minute / 1440
        noaa_times.append(ordinal)
        try:
            noaa_wl.append(float(record["v"]))
        except (ValueError, KeyError):
            noaa_wl.append(np.nan)

    noaa_times_arr = np.array(noaa_times)
    noaa_wl_arr = np.array(noaa_wl)

    # Interpolate with gap awareness (max 6 hour gap = 0.25 days)
    wl = interp1gap(noaa_times_arr, noaa_wl_arr, times, maxgap=0.25)

    # Fill remaining NaN with predictions if needed
    if np.any(np.isnan(wl)):
        logger.info("Filling %d NaN values with predictions", np.sum(np.isnan(wl)))
        pred = _download_predictions(station_id, start_date, end_date, times)
        nan_mask = np.isnan(wl)
        wl[nan_mask] = pred[nan_mask]

    return wl


def _download_predictions(
    station_id: int,
    start_date: datetime,
    end_date: datetime,
    times: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Download predicted water levels from NOAA API."""
    params = {
        "begin_date": start_date.strftime("%Y%m%d"),
        "end_date": end_date.strftime("%Y%m%d"),
        "station": str(station_id),
        "product": "predictions",
        "datum": "NAVD",
        "units": "metric",
        "time_zone": "gmt",
        "format": "json",
        "interval": "h",
        "application": "dune_response_tool",
    }

    response = retry(
        requests.get, NOAA_API_BASE, params=params, timeout=120,
        max_attempts=3, delay=5.0,
    )
    response.raise_for_status()
    data = response.json()

    if "error" in data:
        raise RuntimeError(f"NOAA API error: {data['error']['message']}")

    predictions = data.get("predictions", [])
    if not predictions:
        raise RuntimeError("No tide predictions available for this period")

    pred_times = []
    pred_wl = []
    for record in predictions:
        dt = datetime.strptime(record["t"], "%Y-%m-%d %H:%M")
        ordinal = dt.toordinal() + dt.hour / 24 + dt.minute / 1440
        pred_times.append(ordinal)
        pred_wl.append(float(record["v"]))

    pred_times_arr = np.array(pred_times)
    pred_wl_arr = np.array(pred_wl)

    return np.interp(times, pred_times_arr, pred_wl_arr)
