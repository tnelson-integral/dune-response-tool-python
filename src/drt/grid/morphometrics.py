"""Morphometric database lookup.

Queries the drt_morphology.xlsx database for beach/dune parameters
at a given lat/lon location.
"""

from __future__ import annotations

import importlib.resources
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from drt.models.scenario import Morphometrics

logger = logging.getLogger(__name__)

_morphology_df: pd.DataFrame | None = None


def _get_data_path(filename: str) -> Path:
    """Get path to a package data file."""
    data_ref = importlib.resources.files("drt.data")
    return Path(str(data_ref.joinpath(filename)))


def _load_morphology() -> pd.DataFrame:
    """Load the morphology database (cached after first call)."""
    global _morphology_df
    if _morphology_df is None:
        filepath = _get_data_path("drt_morphology.xlsx")
        logger.info("Loading morphology database from %s", filepath)
        _morphology_df = pd.read_excel(filepath, sheet_name="Morphology")
        _morphology_df.columns = _morphology_df.columns.str.strip()
    return _morphology_df


def lookup_morphometrics(lat: float, lon: float) -> Morphometrics:
    """Find the closest morphometric data point to a given lat/lon.

    Uses simple Euclidean distance in degree space (matching MATLAB behavior).

    Args:
        lat: Latitude (-90 to 90).
        lon: Longitude (-180 to 180).

    Returns:
        Morphometrics populated from the nearest database entry.

    Raises:
        ValueError: If no data point is found within 1 degree.
    """
    df = _load_morphology()

    distances = np.sqrt((df["Lat"] - lat) ** 2 + (df["Lon"] - lon) ** 2)
    imin = distances.idxmin()
    min_dist = distances[imin]

    if min_dist > 1.0:
        raise ValueError(
            f"No morphometric data within 1 degree of ({lat}, {lon}). "
            f"Closest is {min_dist:.2f} degrees away."
        )

    row = df.iloc[imin]
    return Morphometrics(
        dhigh=float(row["DuneCrestElev_m_navd"]),
        dtoe=float(row["DuneToeElev_m_navd"]),
        duneslope=float(row["DuneSlope"]),
        backshoreslope=float(row["BeachSlope"]),
        azimuth=float(row["Azimuth"]),
    )
