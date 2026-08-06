"""Station list lookup from Excel data files.

Provides nearest WIS and NOAA station lookups.
"""

from __future__ import annotations

import importlib.resources
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_wis_df: pd.DataFrame | None = None
_noaa_df: pd.DataFrame | None = None


def _get_data_path(filename: str) -> Path:
    data_ref = importlib.resources.files("drt.data")
    return Path(str(data_ref.joinpath(filename)))


def _load_wis_stations() -> pd.DataFrame:
    global _wis_df
    if _wis_df is None:
        filepath = _get_data_path("drt_env_station_list.xlsx")
        _wis_df = pd.read_excel(filepath, sheet_name="WIS")
        _wis_df.columns = _wis_df.columns.str.strip()
        for col in _wis_df.select_dtypes(include="object").columns:
            _wis_df[col] = _wis_df[col].str.strip()
    return _wis_df


def _load_noaa_stations() -> pd.DataFrame:
    global _noaa_df
    if _noaa_df is None:
        filepath = _get_data_path("drt_env_station_list.xlsx")
        _noaa_df = pd.read_excel(filepath, sheet_name="NOAA_Tides")
        _noaa_df.columns = _noaa_df.columns.str.strip()
        for col in _noaa_df.select_dtypes(include="object").columns:
            _noaa_df[col] = _noaa_df[col].str.strip()
    return _noaa_df


@dataclass
class WISStation:
    station_id: int
    lat: float
    lon: float
    depth: float
    region: str


@dataclass
class NOAAStation:
    station_id: int
    lat: float
    lon: float


def find_closest_wis(lat: float, lon: float, max_distance: float = 5.0) -> WISStation:
    """Find the closest WIS station to a given lat/lon.

    Args:
        lat: Latitude (-90 to 90).
        lon: Longitude (-180 to 180).
        max_distance: Maximum distance in degrees.

    Returns:
        WISStation with closest station info.

    Raises:
        ValueError: If no station within max_distance.
    """
    df = _load_wis_stations()
    distances = np.sqrt((df["Lat"] - lat) ** 2 + (df["Lon"] - lon) ** 2)
    imin = distances.idxmin()
    min_dist = distances[imin]

    if min_dist > max_distance:
        raise ValueError(
            f"No WIS station within {max_distance} degrees of ({lat}, {lon})"
        )

    row = df.iloc[imin]
    return WISStation(
        station_id=int(row["Station"]),
        lat=float(row["Lat"]),
        lon=float(row["Lon"]),
        depth=float(row["Depth(m)"]),
        region=str(row["Region"]),
    )


def find_closest_noaa(lat: float, lon: float, max_distance: float = 5.0) -> NOAAStation:
    """Find the closest NOAA tide station to a given lat/lon.

    Args:
        lat: Latitude (-90 to 90).
        lon: Longitude (-180 to 180).
        max_distance: Maximum distance in degrees.

    Returns:
        NOAAStation with closest station info.

    Raises:
        ValueError: If no station within max_distance.
    """
    df = _load_noaa_stations()
    distances = np.sqrt((df["Lat"] - lat) ** 2 + (df["Lon"] - lon) ** 2)
    imin = distances.idxmin()
    min_dist = distances[imin]

    if min_dist > max_distance:
        raise ValueError(
            f"No NOAA tide station within {max_distance} degrees of ({lat}, {lon})"
        )

    row = df.iloc[imin]
    return NOAAStation(
        station_id=int(row["Station"]),
        lat=float(row["Lat"]),
        lon=float(row["Lon"]),
    )
