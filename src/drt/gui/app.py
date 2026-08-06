"""Streamlit web GUI for the Dune Response Tool.

Replaces the MATLAB App Designer GUI with a modern web interface.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import streamlit as st

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    st.set_page_config(
        page_title="Dune Response Tool",
        page_icon="🌊",
        layout="wide",
    )

    st.title("Dune Response Tool (DRT)")
    st.caption(
        "Rapid coastal foredune evolution prediction — "
        "US Army ERDC Coastal Inlets Research Program"
    )

    # Sidebar: Model Configuration
    with st.sidebar:
        st.header("Model Configuration")

        # Location
        st.subheader("Location")
        col1, col2 = st.columns(2)
        with col1:
            lat = st.number_input("Latitude", -90.0, 90.0, 36.183, format="%.4f")
        with col2:
            lon = st.number_input("Longitude", -180.0, 180.0, -75.75, format="%.4f")

        # Mode
        st.subheader("Simulation Mode")
        mode = st.radio("Mode", ["Hindcast", "Forecast"], horizontal=True)

        # Timing
        st.subheader("Timing")
        if mode == "Hindcast":
            start_date = st.date_input("Start Date", datetime(2012, 10, 25))
            duration = st.number_input("Duration (days)", 1.0, 365.0, 7.0, step=1.0)
        else:
            start_date = datetime.now().date()
            duration = st.number_input("Duration (days)", 1.0, 4.0, 4.0, step=0.5)

        dt = st.number_input("Time Step (hours)", 0.25, 6.0, 1.0, step=0.25)

        # Morphometrics
        st.subheader("Morphology")
        use_database = st.checkbox("Load from database", value=True)

        dhigh = st.number_input("Dune Crest Elevation (m)", 0.1, 20.0, 6.0, step=0.5)
        dtoe = st.number_input("Dune Toe Elevation (m)", 0.0, 10.0, 3.0, step=0.5)
        duneslope = st.number_input("Dune Slope (m/m)", 0.01, 0.6, 0.2, step=0.05)
        beachslope = st.number_input("Beach Slope (m/m)", 0.01, 0.5, 0.1, step=0.01)
        azimuth = st.number_input("Shore Normal (°)", -180.0, 360.0, 70.0, step=5.0)

        # Advanced: Model Parameters
        with st.expander("Advanced Parameters"):
            d50 = st.number_input("Grain Size (mm)", 0.05, 2.0, 0.35, step=0.05)
            wave_runup_factor = st.number_input(
                "Wave Runup Factor", 1.0, 2.0, 1.26, step=0.01
            )
            dune_slope_traj = st.number_input(
                "Dune Slope Trajectory", 0.05, 2.0, 0.54, step=0.01
            )
            dune_erodibility = st.number_input(
                "Dune Erodibility", 0.000001, 1.0, 0.0025, format="%.6f"
            )
            aeolian_coeff = st.number_input(
                "Aeolian Transport Coeff", 0.000001, 10.0, 2.78, step=0.1
            )

        # Ensemble
        st.subheader("Run Type")
        run_type = st.radio("Run Type", ["Deterministic", "Ensemble"], horizontal=True)

    # Main panel
    tab1, tab2 = st.tabs(["Run Model", "Results"])

    with tab1:
        # Map display
        st.subheader("Site Location")
        map_data = {"lat": [lat], "lon": [lon]}
        st.map(map_data, zoom=8)

        # Run button
        if st.button("Run Model", type="primary", use_container_width=True):
            _run_model(
                lat=lat, lon=lon,
                mode=mode.lower(),
                start_date=start_date,
                duration=duration,
                dt=dt,
                dhigh=dhigh, dtoe=dtoe,
                duneslope=duneslope,
                beachslope=beachslope,
                azimuth=azimuth,
                d50=d50,
                wave_runup_factor=wave_runup_factor,
                dune_slope_traj=dune_slope_traj,
                dune_erodibility=dune_erodibility,
                aeolian_coeff=aeolian_coeff,
                run_type=run_type.lower(),
                use_database=use_database,
            )

    with tab2:
        if "scenario" in st.session_state:
            _show_results(st.session_state["scenario"])
        else:
            st.info("Run the model to see results here.")


def _run_model(**kwargs) -> None:  # type: ignore[no-untyped-def]
    """Execute the model pipeline with progress feedback."""
    from drt.accretion.kawamura import run_accretion
    from drt.environment.service import download_environment
    from drt.erosion.palmsten_holman import run_erosion
    from drt.grid.morphometrics import lookup_morphometrics
    from drt.grid.profile import build_profile
    from drt.models.enums import ScenarioType
    from drt.models.scenario import (
        Location,
        ModelParameters,
        Morphometrics,
        Scenario,
        Timing,
    )

    start_dt = datetime.combine(kwargs["start_date"], datetime.min.time())
    end_dt = start_dt + timedelta(days=kwargs["duration"])

    progress = st.progress(0, text="Initializing scenario...")

    scenario = Scenario(
        location=Location(lat=kwargs["lat"], lon=kwargs["lon"]),
        timing=Timing(start_date=start_dt, end_date=end_dt, dt=kwargs["dt"]),
        scenario_type=ScenarioType(kwargs["mode"]),
        morphometrics=Morphometrics(
            dhigh=kwargs["dhigh"],
            dtoe=kwargs["dtoe"],
            duneslope=kwargs["duneslope"],
            backshoreslope=kwargs["beachslope"],
            azimuth=kwargs["azimuth"],
        ),
        model_parameters=ModelParameters(
            d50=kwargs["d50"],
            WaveRunupFactor=kwargs["wave_runup_factor"],
            DuneSlopeTrajectory=kwargs["dune_slope_traj"],
            DuneErodibility=kwargs["dune_erodibility"],
            AeolianTransportCoefficient=kwargs["aeolian_coeff"],
        ),
    )

    # Load morphometrics from database if requested
    if kwargs["use_database"]:
        try:
            progress.progress(5, text="Looking up morphometrics from database...")
            morph = lookup_morphometrics(kwargs["lat"], kwargs["lon"])
            scenario.morphometrics = morph
        except ValueError as e:
            st.warning(f"Database lookup failed: {e}. Using manual values.")

    try:
        # Download environment data
        progress.progress(10, text="Downloading environmental data...")
        scenario = download_environment(scenario)

        # Build profile
        progress.progress(60, text="Building cross-shore profile...")
        scenario = build_profile(scenario)

        # Run erosion model
        progress.progress(70, text="Running erosion model...")
        scenario = run_erosion(scenario)

        # Run accretion model
        progress.progress(85, text="Running accretion model...")
        scenario = run_accretion(scenario)

        progress.progress(100, text="Complete!")
        st.session_state["scenario"] = scenario
        st.success("Model run complete! Switch to the Results tab to view output.")

    except Exception as e:
        st.error(f"Model run failed: {e}")
        logger.exception("Model run failed")


def _show_results(scenario: Scenario) -> None:
    """Display model results with matplotlib plots."""
    from drt.plotting.deterministic import plot_deterministic

    st.subheader("Model Results")

    assert scenario.erosion_results is not None
    assert scenario.accretion_results is not None

    # Summary metrics
    col1, col2, col3 = st.columns(3)
    cumDV_erosion = -np.cumsum(scenario.erosion_results.dV)
    cumDV_accretion = np.cumsum(scenario.accretion_results.dV)
    cumDV_net = cumDV_accretion + cumDV_erosion

    with col1:
        st.metric("Total Erosion", f"{cumDV_erosion[-1]:.2f} m³/m")
    with col2:
        st.metric("Total Accretion", f"{cumDV_accretion[-1]:.2f} m³/m")
    with col3:
        st.metric("Net Volume Change", f"{cumDV_net[-1]:.2f} m³/m")

    # Assessment
    if cumDV_net[-1] > -0.5:
        st.success("Assessment: No or Minimal Net Dune Erosion Predicted")
    elif cumDV_net[-1] > -5:
        st.warning("Assessment: Minor Dune Erosion Predicted")
    else:
        st.error("Assessment: Substantial Dune Erosion Predicted")

    # Plot
    fig = plot_deterministic(scenario)
    st.pyplot(fig)


if __name__ == "__main__":
    main()
