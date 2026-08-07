"""SRTM15+ bathymetry lookup via ERDDAP."""

from __future__ import annotations

import logging

import requests

from drt.utils.geo import wrap_to_360

logger = logging.getLogger(__name__)

SRTM_ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/srtm15plus.csv"


def get_bathymetry(lat: float, lon: float) -> float:
    """Get ocean depth at a location from SRTM15+ via ERDDAP.

    Args:
        lat: Latitude.
        lon: Longitude.

    Returns:
        Depth in meters (positive downward). Returns 100.0 on failure.
    """
    lon360 = float(wrap_to_360(lon))
    url = f"{SRTM_ERDDAP}?z[({lat}):1:({lat})][({lon360}):1:({lon360})]"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        lines = response.text.strip().split("\n")
        if len(lines) >= 3:
            depth = float(lines[2].split(",")[-1])
            return abs(depth)
    except Exception as e:
        logger.warning("Bathymetry lookup failed: %s. Using default.", e)

    return 100.0
