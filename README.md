# Dune Response Tool

A Python package for the rapid simulation of coastal foredune evolution during storms, funded by the US Army Engineer Research and Development Center (ERDC) Coastal Inlets Research Program (CIRP).

The tool automatically develops boundary conditions and runs simple dune erosion and accretion models:

- **Dune erosion** — Palmsten and Holman (2012)
- **Aeolian transport** — Kawamura (1951) with fetch limitation from Delgado-Fernandez (2011)

Databases of beach and dune morphology are included for model setup, and the tool interfaces with web services to access wind, wave, and tide data for both hindcast and forecast datasets.

> **Note:** This package was originally written in MATLAB and has been converted to a Python package (v1.0.0). The MATLAB source has been removed from this branch.

## Installation

Requires Python 3.11+.

```bash
# Core package
pip install -e .

# With desktop GUI
pip install -e ".[gui]"

# With development tools
pip install -e ".[dev]"
```

## Usage

### Command line

```bash
# Run a hindcast scenario
drt --lat 36.18 --lon -75.75 --start 2012-10-25 --end 2012-10-30 --type hindcast

# Launch the desktop GUI
drt --gui
```

### Jupyter notebook

A notebook for running the model with user-supplied CSV data (no network required) is provided in `notebooks/drt_local_run.ipynb`. It expects:

- `profile.csv` — cross-shore profile with columns `x` (m) and `z` (m NAVD)
- `hydrodynamics.csv` — time series with columns `datetime`, `Hs`, `Tp`, `direction`, `water_level`, `wind_speed`, `wind_direction`

Sample CSV files are included in the `notebooks/` directory.

### Standalone executable

A PyInstaller build script is provided for creating a standalone Windows desktop application:

```bash
pip install -e ".[build]"
build_exe.bat
```

The output is written to `dist/DuneResponseTool/`.

## Project structure

```
src/drt/
├── accretion/          # Kawamura aeolian transport model
├── data/               # Station lists, morphology database, logos
├── environment/        # Web service data acquisition (WIS, NOAA, GFS, ESTOFS)
├── erosion/            # Palmsten-Holman dune erosion model
├── grid/               # Cross-shore profile construction
├── gui/                # PyQt6 desktop GUI
├── models/             # Pydantic data models (Scenario, WaveData, etc.)
├── physics/            # Wave transformation (dispersion, shoaling, refraction)
├── plotting/           # Deterministic and ensemble result plots
└── utils/              # Interpolation, geo utilities, retry logic
tests/                  # pytest test suite
notebooks/              # Jupyter notebook for offline/local runs
```

## Contact

For questions on this tool contact Nick Cohn (nicholas.t.cohn@erdc.dren.mil)