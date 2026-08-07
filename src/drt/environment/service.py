"""Environment data acquisition orchestrator.

Main entry point that coordinates downloading of waves, winds, and tides
for both hindcast and forecast modes. Port of drt_env.m top-level function.
"""

from __future__ import annotations

import logging

import numpy as np

from drt.environment.estofs import download_estofs
from drt.environment.gfs_winds import gfs_forecast_download
from drt.environment.noaa_tides import noaa_download_predictions, noaa_download_tides
from drt.environment.stations import find_closest_noaa, find_closest_wis
from drt.environment.wavewatch3 import ww3_forecast_download
from drt.environment.wis import wis_download
from drt.models.enums import ScenarioType
from drt.models.scenario import Scenario, TideData, WaveData, WindData

logger = logging.getLogger(__name__)


def download_environment(scenario: Scenario) -> Scenario:
    """Download all environmental forcing data for the scenario.

    Dispatches to hindcast or forecast workflows based on scenario type.

    Args:
        scenario: Scenario with location, timing, and type configured.

    Returns:
        Scenario with environment data (waves, winds, tides) populated.
    """
    if scenario.scenario_type == ScenarioType.HINDCAST:
        return _download_hindcast(scenario)
    else:
        return _download_forecast(scenario)


def _download_hindcast(scenario: Scenario) -> Scenario:
    """Hindcast workflow: WIS waves/winds + NOAA verified tides."""
    assert scenario.timing.times is not None
    assert scenario.timing.end_date is not None

    lat = scenario.location.lat
    lon = scenario.location.lon
    times = scenario.timing.times

    # Find closest WIS station and download wave/wind data
    logger.info("Finding closest WIS station...")
    wis_station = find_closest_wis(lat, lon)
    logger.info(
        "WIS station %d (%.2f, %.2f) depth=%.0fm region=%s",
        wis_station.station_id, wis_station.lat, wis_station.lon,
        wis_station.depth, wis_station.region,
    )

    logger.info("Downloading WIS wave and wind data...")
    waves_dict, winds_dict = wis_download(
        station=wis_station,
        start_date=scenario.timing.start_date,
        end_date=scenario.timing.end_date,
        times=times,
        azimuth=scenario.morphometrics.azimuth,
    )

    # Find closest NOAA station and download tides
    logger.info("Finding closest NOAA tide station...")
    noaa_station = find_closest_noaa(lat, lon)
    logger.info("NOAA station %d (%.2f, %.2f)", noaa_station.station_id, noaa_station.lat, noaa_station.lon)

    logger.info("Downloading NOAA tide data...")
    tides_dict = noaa_download_tides(
        station=noaa_station,
        start_date=scenario.timing.start_date,
        end_date=scenario.timing.end_date,
        times=times,
    )

    # Populate scenario
    scenario.environment.waves = WaveData(
        Hs_deepwater=waves_dict["Hs_deepwater"],
        Tp=waves_dict["Tp"],
        D_deepwater=waves_dict["D_deepwater"],
        Hs_25m=waves_dict["Hs_25m"],
        L_25m=waves_dict["L_25m"],
        D_25m=waves_dict["D_25m"],
        depth=waves_dict["depth"],
    )
    scenario.environment.winds = WindData(
        windSpeed=winds_dict["windSpeed"],
        windDirection=winds_dict["windDirection"],
    )
    scenario.environment.tides = TideData(wl=tides_dict["wl"])

    return scenario


def _download_forecast(scenario: Scenario) -> Scenario:
    """Forecast workflow: WW3 waves + GFS winds + NOAA predictions + ESTOFS surge."""
    lat = scenario.location.lat
    lon = scenario.location.lon

    # Download WW3 forecast (this also determines the time grid)
    logger.info("Downloading WaveWatch III forecast...")
    waves_dict, forecast_times = ww3_forecast_download(
        lat=lat, lon=lon, azimuth=scenario.morphometrics.azimuth,
    )

    # Update timing from forecast
    scenario.timing.times = forecast_times
    times = forecast_times

    # Download GFS winds
    logger.info("Downloading GFS forecast winds...")
    winds_dict = gfs_forecast_download(lat=lat, lon=lon, times=times)

    # Download NOAA predicted tides
    logger.info("Downloading NOAA tide predictions...")
    noaa_station = find_closest_noaa(lat, lon)

    from datetime import datetime
    start_dt = datetime.fromordinal(int(times[0]))
    end_dt = datetime.fromordinal(int(times[-1]) + 1)

    tides_dict = noaa_download_predictions(
        station=noaa_station,
        start_date=start_dt,
        end_date=end_dt,
        times=times,
    )

    # Try adding ESTOFS storm surge
    logger.info("Downloading ESTOFS storm surge forecast...")
    wis_station = find_closest_wis(lat, lon)
    try:
        tides_dict = download_estofs(
            lat=lat, lon=lon,
            region=wis_station.region,
            times=times,
            tides_wl=tides_dict["wl"],
        )
    except Exception as e:
        logger.warning("ESTOFS download failed: %s. Using tides only (no surge).", e)

    # Populate scenario
    scenario.environment.waves = WaveData(
        Hs_deepwater=waves_dict["Hs_deepwater"],
        Tp=waves_dict["Tp"],
        D_deepwater=waves_dict["D_deepwater"],
        Hs_25m=waves_dict["Hs_25m"],
        L_25m=waves_dict["L_25m"],
        D_25m=waves_dict["D_25m"],
        depth=waves_dict["depth"],
    )
    scenario.environment.winds = WindData(
        windSpeed=winds_dict["windSpeed"],
        windDirection=winds_dict["windDirection"],
    )
    scenario.environment.tides = TideData(
        wl=tides_dict["wl"],
        surge=tides_dict.get("surge"),
    )

    return scenario
