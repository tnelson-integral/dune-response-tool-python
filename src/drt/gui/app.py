"""PyQt6 desktop GUI for the Dune Response Tool."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QDate, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDateEdit,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelWorker(QThread):
    """Background thread that runs the DRT model pipeline."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, params: dict) -> None:
        super().__init__()
        self.params = params

    def run(self) -> None:
        try:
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

            p = self.params
            start_dt = datetime.combine(p["start_date"], datetime.min.time())
            end_dt = start_dt + timedelta(days=p["duration"])

            self.progress.emit(5, "Initializing scenario...")

            scenario = Scenario(
                location=Location(lat=p["lat"], lon=p["lon"]),
                timing=Timing(start_date=start_dt, end_date=end_dt, dt=p["dt"]),
                scenario_type=ScenarioType(p["mode"]),
                morphometrics=Morphometrics(
                    dhigh=p["dhigh"],
                    dtoe=p["dtoe"],
                    duneslope=p["duneslope"],
                    backshoreslope=p["beachslope"],
                    azimuth=p["azimuth"],
                ),
                model_parameters=ModelParameters(
                    d50=p["d50"],
                    WaveRunupFactor=p["wave_runup_factor"],
                    DuneSlopeTrajectory=p["dune_slope_traj"],
                    DuneErodibility=p["dune_erodibility"],
                    AeolianTransportCoefficient=p["aeolian_coeff"],
                ),
            )

            if p["use_database"]:
                try:
                    self.progress.emit(8, "Looking up morphometrics...")
                    morph = lookup_morphometrics(p["lat"], p["lon"])
                    scenario.morphometrics = morph
                except ValueError:
                    pass

            self.progress.emit(10, "Downloading environmental data...")
            scenario = download_environment(scenario)

            self.progress.emit(60, "Building cross-shore profile...")
            scenario = build_profile(scenario)

            self.progress.emit(70, "Running erosion model...")
            scenario = run_erosion(scenario)

            self.progress.emit(85, "Running accretion model...")
            scenario = run_accretion(scenario)

            self.progress.emit(100, "Complete!")
            self.finished.emit(scenario)

        except Exception as e:
            logger.exception("Model run failed")
            self.error.emit(str(e))


class InputPanel(QScrollArea):
    """Scrollable left panel with all model input parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setMinimumWidth(280)
        self.setMaximumWidth(350)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(10)

        # Location
        loc_group = QGroupBox("Location")
        loc_layout = QVBoxLayout(loc_group)

        self.lat_spin = self._make_spin("Latitude", -90.0, 90.0, 36.183, 4, loc_layout)
        self.lon_spin = self._make_spin("Longitude", -180.0, 180.0, -75.75, 4, loc_layout)
        layout.addWidget(loc_group)

        # Mode
        mode_group = QGroupBox("Simulation Mode")
        mode_layout = QVBoxLayout(mode_group)
        self.hindcast_radio = QRadioButton("Hindcast")
        self.hindcast_radio.setChecked(True)
        self.forecast_radio = QRadioButton("Forecast")
        mode_layout.addWidget(self.hindcast_radio)
        mode_layout.addWidget(self.forecast_radio)
        layout.addWidget(mode_group)

        # Timing
        time_group = QGroupBox("Timing")
        time_layout = QVBoxLayout(time_group)

        time_layout.addWidget(QLabel("Start Date"))
        self.start_date = QDateEdit()
        self.start_date.setDate(QDate(2012, 10, 25))
        self.start_date.setCalendarPopup(True)
        time_layout.addWidget(self.start_date)

        self.duration_spin = self._make_spin(
            "Duration (days)", 1.0, 365.0, 7.0, 1, time_layout
        )
        self.dt_spin = self._make_spin(
            "Time Step (hours)", 0.25, 6.0, 1.0, 2, time_layout
        )
        layout.addWidget(time_group)

        # Morphology
        morph_group = QGroupBox("Morphology")
        morph_layout = QVBoxLayout(morph_group)

        self.use_database = QCheckBox("Load from database")
        self.use_database.setChecked(True)
        morph_layout.addWidget(self.use_database)

        self.dhigh_spin = self._make_spin(
            "Dune Crest (m)", 0.1, 20.0, 6.0, 1, morph_layout
        )
        self.dtoe_spin = self._make_spin(
            "Dune Toe (m)", 0.0, 10.0, 3.0, 1, morph_layout
        )
        self.duneslope_spin = self._make_spin(
            "Dune Slope (m/m)", 0.01, 0.6, 0.2, 2, morph_layout
        )
        self.beachslope_spin = self._make_spin(
            "Beach Slope (m/m)", 0.01, 0.5, 0.1, 2, morph_layout
        )
        self.azimuth_spin = self._make_spin(
            "Shore Normal (°)", -180.0, 360.0, 70.0, 1, morph_layout
        )
        layout.addWidget(morph_group)

        # Advanced Parameters (collapsible)
        self.adv_group = QGroupBox("Advanced Parameters")
        self.adv_group.setCheckable(True)
        self.adv_group.setChecked(False)
        adv_layout = QVBoxLayout(self.adv_group)

        self.d50_spin = self._make_spin(
            "Grain Size d50 (mm)", 0.05, 2.0, 0.35, 2, adv_layout
        )
        self.wave_runup_spin = self._make_spin(
            "Wave Runup Factor", 1.0, 2.0, 1.26, 2, adv_layout
        )
        self.dune_slope_traj_spin = self._make_spin(
            "Dune Slope Trajectory", 0.05, 2.0, 0.54, 2, adv_layout
        )
        self.dune_erodibility_spin = self._make_spin(
            "Dune Erodibility", 0.000001, 1.0, 0.0025, 6, adv_layout
        )
        self.aeolian_coeff_spin = self._make_spin(
            "Aeolian Transport Coeff", 0.000001, 10.0, 2.78, 2, adv_layout
        )
        layout.addWidget(self.adv_group)

        layout.addStretch()
        self.setWidget(container)

    def _make_spin(
        self,
        label: str,
        min_val: float,
        max_val: float,
        default: float,
        decimals: int,
        parent_layout: QVBoxLayout,
    ) -> QDoubleSpinBox:
        parent_layout.addWidget(QLabel(label))
        spin = QDoubleSpinBox()
        spin.setRange(min_val, max_val)
        spin.setValue(default)
        spin.setDecimals(decimals)
        spin.setSingleStep(10 ** (-decimals))
        parent_layout.addWidget(spin)
        return spin

    def get_params(self) -> dict:
        """Collect all input values into a dictionary."""
        qdate = self.start_date.date()
        from datetime import date

        start = date(qdate.year(), qdate.month(), qdate.day())
        mode = "hindcast" if self.hindcast_radio.isChecked() else "forecast"

        return {
            "lat": self.lat_spin.value(),
            "lon": self.lon_spin.value(),
            "mode": mode,
            "start_date": start,
            "duration": self.duration_spin.value(),
            "dt": self.dt_spin.value(),
            "dhigh": self.dhigh_spin.value(),
            "dtoe": self.dtoe_spin.value(),
            "duneslope": self.duneslope_spin.value(),
            "beachslope": self.beachslope_spin.value(),
            "azimuth": self.azimuth_spin.value(),
            "d50": self.d50_spin.value(),
            "wave_runup_factor": self.wave_runup_spin.value(),
            "dune_slope_traj": self.dune_slope_traj_spin.value(),
            "dune_erodibility": self.dune_erodibility_spin.value(),
            "aeolian_coeff": self.aeolian_coeff_spin.value(),
            "use_database": self.use_database.isChecked(),
        }


class ResultsPanel(QWidget):
    """Right panel showing map, metrics, and the matplotlib figure."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)

        # Location map (small matplotlib canvas)
        self.map_figure = Figure(figsize=(5, 3))
        self.map_canvas = FigureCanvasQTAgg(self.map_figure)
        self.map_canvas.setMaximumHeight(250)
        layout.addWidget(self.map_canvas)
        self._draw_map(36.183, -75.75)

        # Metrics row
        metrics_layout = QHBoxLayout()
        self.erosion_label = QLabel("Erosion: --")
        self.accretion_label = QLabel("Accretion: --")
        self.net_label = QLabel("Net: --")
        self.assessment_label = QLabel("")

        for lbl in (self.erosion_label, self.accretion_label, self.net_label):
            lbl.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            metrics_layout.addWidget(lbl)

        layout.addLayout(metrics_layout)

        self.assessment_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        layout.addWidget(self.assessment_label)

        # Matplotlib canvas for results
        self.figure = Figure(figsize=(14, 9))
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)

        # Placeholder text
        self.placeholder = QLabel("Run the model to see results here.")
        self.placeholder.setFont(QFont("Segoe UI", 12))
        self.placeholder.setStyleSheet("color: #888;")
        layout.addWidget(self.placeholder)
        self.canvas.hide()

    def _draw_map(self, lat: float, lon: float) -> None:
        """Draw a simple location map with the site marker."""
        self.map_figure.clear()
        ax = self.map_figure.add_subplot(111)

        # Draw a simple reference grid with coastline approximation
        ax.set_xlim(lon - 3, lon + 3)
        ax.set_ylim(lat - 2, lat + 2)
        ax.set_facecolor("#D4E6F1")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Site Location", fontsize=10)
        ax.grid(True, alpha=0.3)

        # Plot site marker
        ax.plot(lon, lat, "r*", markersize=20, markeredgecolor="darkred", zorder=5)
        ax.annotate(
            f"  ({lat:.3f}, {lon:.3f})",
            (lon, lat),
            fontsize=8,
            color="darkred",
            fontweight="bold",
        )

        self.map_figure.tight_layout()
        self.map_canvas.draw()

    def update_map(self, lat: float, lon: float) -> None:
        """Update the map marker position."""
        self._draw_map(lat, lon)

    def show_results(self, scenario: object) -> None:
        """Display results from a completed scenario."""
        from drt.plotting.deterministic import plot_deterministic

        assert hasattr(scenario, "erosion_results") and scenario.erosion_results is not None
        assert hasattr(scenario, "accretion_results") and scenario.accretion_results is not None

        cumDV_erosion = -np.cumsum(scenario.erosion_results.dV)
        cumDV_accretion = np.cumsum(scenario.accretion_results.dV)
        cumDV_net = cumDV_accretion + cumDV_erosion

        self.erosion_label.setText(f"Erosion: {cumDV_erosion[-1]:.2f} m³/m")
        self.accretion_label.setText(f"Accretion: {cumDV_accretion[-1]:.2f} m³/m")
        self.net_label.setText(f"Net: {cumDV_net[-1]:.2f} m³/m")

        if cumDV_net[-1] > -0.5:
            self.assessment_label.setText("No or Minimal Net Dune Erosion Predicted")
            self.assessment_label.setStyleSheet("color: green;")
        elif cumDV_net[-1] > -5:
            self.assessment_label.setText("Minor Dune Erosion Predicted")
            self.assessment_label.setStyleSheet("color: #CC6600;")
        else:
            self.assessment_label.setText("Substantial Dune Erosion Predicted")
            self.assessment_label.setStyleSheet("color: red;")

        # Render matplotlib figure
        self.figure.clear()
        fig = plot_deterministic(scenario)

        # Copy axes from the generated figure into our embedded figure
        self.figure.clear()
        for ax in fig.axes:
            ax.figure = self.figure
            self.figure.add_axes(ax)

        self.figure.set_size_inches(14, 9)
        self.figure.tight_layout()
        self.canvas.draw()

        self.placeholder.hide()
        self.canvas.show()

        import matplotlib.pyplot as plt
        plt.close(fig)


class DRTMainWindow(QMainWindow):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Dune Response Tool (DRT)")
        self.setMinimumSize(1200, 700)
        self.worker: ModelWorker | None = None

        # Central widget with splitter
        splitter = QSplitter()

        self.input_panel = InputPanel()
        self.results_panel = ResultsPanel()

        splitter.addWidget(self.input_panel)
        splitter.addWidget(self.results_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        # Main layout with run button and progress
        central = QWidget()
        main_layout = QVBoxLayout(central)

        # Top toolbar
        toolbar_layout = QHBoxLayout()
        toolbar_layout.addWidget(
            QLabel("Dune Response Tool - Rapid Coastal Foredune Evolution Prediction")
        )
        toolbar_layout.addStretch()

        self.run_button = QPushButton("Run Model")
        self.run_button.setFixedWidth(120)
        self.run_button.setStyleSheet(
            "QPushButton { background-color: #2196F3; color: white; "
            "font-weight: bold; padding: 8px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #1976D2; }"
            "QPushButton:disabled { background-color: #BDBDBD; }"
        )
        self.run_button.clicked.connect(self._on_run)
        toolbar_layout.addWidget(self.run_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)
        self.progress_bar.setVisible(False)
        toolbar_layout.addWidget(self.progress_bar)

        main_layout.addLayout(toolbar_layout)
        main_layout.addWidget(splitter)

        self.setCentralWidget(central)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Connect lat/lon changes to map update
        self.input_panel.lat_spin.valueChanged.connect(self._update_map)
        self.input_panel.lon_spin.valueChanged.connect(self._update_map)

    def _update_map(self) -> None:
        lat = self.input_panel.lat_spin.value()
        lon = self.input_panel.lon_spin.value()
        self.results_panel.update_map(lat, lon)

    def _on_run(self) -> None:
        """Start the model run in a background thread."""
        params = self.input_panel.get_params()

        self.run_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_bar.showMessage("Running model...")

        self.worker = ModelWorker(params)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, value: int, message: str) -> None:
        self.progress_bar.setValue(value)
        self.status_bar.showMessage(message)

    def _on_finished(self, scenario: object) -> None:
        self.run_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Model run complete!")
        self.results_panel.show_results(scenario)

    def _on_error(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_bar.showMessage("Error!")
        QMessageBox.critical(self, "Model Error", f"Model run failed:\n\n{message}")


def main() -> None:
    """Launch the DRT desktop application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Dune Response Tool")
    app.setStyle("Fusion")

    window = DRTMainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
