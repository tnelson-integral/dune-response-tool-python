"""CLI entry point for the Dune Response Tool."""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="drt",
        description="Dune Response Tool - Rapid coastal foredune evolution prediction",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Streamlit web GUI",
    )
    parser.add_argument("--lat", type=float, help="Latitude of site")
    parser.add_argument("--lon", type=float, help="Longitude of site")
    parser.add_argument("--start", type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--duration", type=float, default=7.0, help="Duration in days")
    parser.add_argument(
        "--mode",
        choices=["hindcast", "forecast"],
        default="hindcast",
        help="Simulation mode",
    )

    args = parser.parse_args()

    if args.gui:
        try:
            import subprocess

            subprocess.run(
                [sys.executable, "-m", "streamlit", "run", "src/drt/gui/app.py"],
                check=True,
            )
        except ImportError:
            print("GUI requires the 'gui' extras: pip install dune-response-tool[gui]")
            sys.exit(1)
    elif args.lat is not None and args.lon is not None and args.start is not None:
        from datetime import datetime, timedelta

        from drt.environment.service import download_environment
        from drt.models.scenario import (
            Location,
            ModelParameters,
            Morphometrics,
            Scenario,
            Timing,
        )
        from drt.models.enums import ScenarioType

        start = datetime.fromisoformat(args.start)
        end = start + timedelta(days=args.duration)
        mode = ScenarioType(args.mode)

        scenario = Scenario(
            location=Location(lat=args.lat, lon=args.lon),
            timing=Timing(start_date=start, end_date=end),
            scenario_type=mode,
            morphometrics=Morphometrics(),
            model_parameters=ModelParameters(),
        )

        print(f"Running DRT: {args.lat}, {args.lon} | {args.start} for {args.duration} days")
        scenario = download_environment(scenario)

        from drt.accretion.kawamura import run_accretion
        from drt.erosion.palmsten_holman import run_erosion
        from drt.grid.profile import build_profile

        scenario = build_profile(scenario)
        scenario = run_erosion(scenario)
        scenario = run_accretion(scenario)

        print("Simulation complete.")
        print(
            f"  Net erosion: {sum(scenario.erosion_results.dV):.2f} m³/m"  # type: ignore[union-attr]
        )
        print(
            f"  Net accretion: {sum(scenario.accretion_results.dV):.2f} m³/m"  # type: ignore[union-attr]
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
