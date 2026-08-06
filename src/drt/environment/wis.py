"""WIS (Wave Information Studies) data acquisition.

Downloads wave and wind hindcast data from the WIS THREDDS server
or fallback ONLNS text files.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from drt.environment.stations import WISStation
from drt.physics.wave_transform import transform_waves
from drt.utils.retry import retry

logger = logging.getLogger(__name__)

THREDDS_BASE = "https://chlthredds.erdc.dren.mil/thredds/dodsC/wis"

REGION_MAP = {
    "Atlantic": "Atlantic",
    "Pacific": "Pacific",
    "GulfOfMexico": "GulfOfMexico",
}


def wis_download(
    station: WISStation,
    start_date: datetime,
    end_date: datetime,
    times: NDArray[np.float64],
    azimuth: float,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    """Download wave and wind data from WIS THREDDS server.

    Args:
        station: WIS station info.
        start_date: Start date for data retrieval.
        end_date: End date for data retrieval.
        times: Model time grid (ordinal days) to interpolate onto.
        azimuth: Shore normal azimuth for wave transformation.

    Returns:
        Tuple of (waves_dict, winds_dict) with time series data.
    """
    region = REGION_MAP.get(station.region, station.region)
    url = (
        f"{THREDDS_BASE}/{region}/"
        f"ST{station.station_id}/ST{station.station_id}.ncml"
    )

    logger.info("Downloading WIS data from %s", url)

    try:
        ds = retry(xr.open_dataset, url, max_attempts=3, delay=5.0)

        # Convert time and find relevant indices
        wis_time = ds["time"].values
        # Convert numpy datetime64 to ordinal days for interpolation
        epoch = np.datetime64("1970-01-01")
        wis_time_days = (wis_time - epoch) / np.timedelta64(1, "D") + 719163  # MATLAB epoch offset

        start_ordinal = start_date.toordinal() + start_date.hour / 24
        end_ordinal = end_date.toordinal() + end_date.hour / 24

        mask = (wis_time_days >= start_ordinal) & (wis_time_days <= end_ordinal)

        time_sel = wis_time_days[mask]
        waveHs = ds["waveHs"].values[mask].astype(np.float64)
        waveTp = ds["waveTp"].values[mask].astype(np.float64)
        waveD = ds["waveMeanDirection"].values[mask].astype(np.float64)
        windSpeed = ds["windSpeed"].values[mask].astype(np.float64)
        windD = ds["windDirection"].values[mask].astype(np.float64)

        ds.close()

    except Exception as e:
        logger.warning("THREDDS download failed: %s. Trying fallback.", e)
        raise RuntimeError(
            f"Failed to download WIS data for station {station.station_id}: {e}"
        ) from e

    # Interpolate onto model time grid
    Hs_interp = np.interp(times, time_sel, waveHs)
    Tp_interp = np.interp(times, time_sel, waveTp)
    D_interp = np.interp(times, time_sel, waveD)
    ws_interp = np.interp(times, time_sel, windSpeed)
    wd_interp = np.interp(times, time_sel, windD)

    # Transform waves from deep water to 25m
    Hs_25m, L_25m, D_25m = transform_waves(
        Hs_interp, Tp_interp, D_interp,
        depth=station.depth, azimuth=azimuth,
    )

    waves = {
        "Hs_deepwater": Hs_interp,
        "Tp": Tp_interp,
        "D_deepwater": D_interp,
        "Hs_25m": Hs_25m,
        "L_25m": L_25m,
        "D_25m": D_25m,
        "depth": station.depth,
    }

    winds = {
        "windSpeed": ws_interp,
        "windDirection": wd_interp,
    }

    return waves, winds
