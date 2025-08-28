"""
VR/AR Therapy Prototype GUI (Single-file)

Features:
- PySide6 GUI for scenario selection and session control
- Mock physiological sensor stream (heart rate, GSR) with option to plug real sensors
- Real-time plotting of sensor values using matplotlib
- Adaptive difficulty algorithm that adjusts scenario intensity based on physiology
- Guided therapeutic exercises panel
- Session logging to CSV for therapist review
- Export and load session logs

How to run:
1. Install dependencies:
   pip install PySide6 matplotlib pandas numpy
2. Run in Visual Studio Code or terminal:
   python vr_ar_therapy_prototype.py

Notes:
- This is a prototype. Not a medical device. Use under clinical supervision if used for therapy.
- Replace mock_sensor.py sections with real sensor interfaces (e.g., BLE heart rate, GSR APIs).
- To integrate with a VR engine (Unity/Unreal), consider a websocket or TCP connection to send intensity and receive events.

"""

import sys
import csv
import time
import threading
import random
from datetime import datetime
from collections import deque

import numpy as np
import pandas as pd

from PySide6.QtCore import Qt, QTimer, Signal, QObject
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QTextEdit, QSlider, QFileDialog, QGroupBox, QFormLayout, QSpinBox,
    QMessageBox, QCheckBox
)
from PySide6.QtGui import QFont

# Matplotlib embedding
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# -----------------------------
# Mock sensor stream (replace with real sensors)
# -----------------------------
class SensorStream(QObject):
    new_data = Signal(float, float)  # heart_rate, gsr

    def __init__(self, interval_ms=500):
        super().__init__()
        self.interval_ms = interval_ms
        self.running = False
        self._hr = 70.0
        self._gsr = 0.5
        self._lock = threading.Lock()

    def start(self):
        self.running = True
        threading.Thread(target=self._run_loop, daemon=True).start()

    def stop(self):
        self.running = False

    def _run_loop(self):
        while self.running:
            with self._lock:
                # small random walk for HR
                self._hr += random.uniform(-1.2, 1.2)
                self._hr = max(40, min(140, self._hr))
                # GSR simulated between 0 and 5 microsiemens (normalized 0-1 here)
                self._gsr += random.uniform(-0.05, 0.05)
                self._gsr = max(0.0, min(3.0, self._gsr))

            self.new_data.emit(self._hr, self._gsr)
            time.sleep(self.interval_ms / 1000.0)

    # Replace these methods to feed from real sensor APIs
    def set_hr(self, value):
        with self._lock:
            self._hr = value

    def set_gsr(self, value):
        with self._lock:
            self._gsr = value


# -----------------------------
# Adaptive difficulty algorithm
# -----------------------------
class AdaptiveController:
    """Simple adaptive logic:
    - Maintain baseline HR/GSR at session start
    - If HR or GSR rises above threshold (relative to baseline), reduce intensity
    - If stable or below target, gradually increase intensity
    """
    def __init__(self, hr_threshold=0.15, gsr_threshold=0.30, min_intensity=0, max_intensity=10):
        self.hr_threshold = hr_threshold
        self.gsr_threshold = gsr_threshold
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity
        self.baseline_hr = None
        self.baseline_gsr = None
        self.current_intensity = (min_intensity + max_intensity) // 2

    def set_baseline(self, hr, gsr):
        self.baseline_hr = hr
        self.baseline_gsr = gsr
        print(f"Baseline set HR={hr:.1f}, GSR={gsr:.2f}")

    def update(self, hr, gsr):
        if self.baseline_hr is None or self.baseline_gsr is None:
            return self.current_intensity

        hr_delta = (hr - self.baseline_hr) / max(1.0, self.baseline_hr)
        gsr_delta = (gsr - self.baseline_gsr) / max(0.01, self.baseline_gsr)

        # Weighted combination
        stress_score = 0.7 * hr_delta + 0.3 * gsr_delta

        # If stress_score exceeds thresholds, reduce intensity
        if stress_score > self.hr_threshold:
            self.current_intensity = max(self.min_intensity, self.current_intensity - 1)
        elif stress_score < -0.05:
            # user calming below baseline, increase gradually
            self.current_intensity = min(self.max_intensity, self.current_intensity + 1)
        # else maintain

        return self.current_intensity


# -----------------------------
# GUI Application
# -----------------------------
class TherapyApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VR/AR Therapy Prototype")
        self.resize(1100, 700)
        self._setup_ui()

        # Data buffers
        self.hr_buffer = deque(maxlen=300)
        self.gsr_buffer = deque(maxlen=300)
        self.time_buffer = deque(maxlen=300)

        # Sensor & controller
        self.sensor = SensorStream(interval_ms=500)
        self.sensor.new_data.connect(self.on_new_sensor_data)
        self.controller = AdaptiveController()

        self.logging = False
        self.session_log = []
        self.session_active = False
        self.session_start_time = None

        # Timer to refresh plot
        self.plot_timer = QTimer()
        self.plot_timer.setInterval(600)
        self.plot_timer.timeout.connect(self.update_plot)

    def _setup_ui(self):
        layout = QHBoxLayout(self)

        # Left panel: controls & metrics
        left = QVBoxLayout()
        left.addWidget(self._make_session_group())
        left.addWidget(self._make_controls_group())
        left.addWidget(self._make_metrics_group())
        left.addStretch()

        # Right panel: plot and therapy text
        right = QVBoxLayout()
        right.addWidget(self._make_plot_group())
        right.addWidget(self._make_exercises_group())

        layout.addLayout(left, 3)
        layout.addLayout(right, 7)

    def _make_session_group(self):
        box = QGroupBox("Session & Scenario")
        layout = QFormLayout()

        self.scenario_combo = QComboBox()
        scenarios = [
            "Heights (elevator rooftop)",
            "Public speaking (audience)",
            "Flying (boarding & turbulence)",
            "Closed spaces (elevator)",
            "Social interaction (conversation)",
        ]
        self.scenario_combo.addItems(scenarios)

        self.intensity_slider = QSlider(Qt.Horizontal)
        self.intensity_slider.setRange(0, 10)
        self.intensity_slider.setValue(5)

        layout.addRow("Scenario:", self.scenario_combo)
        layout.addRow("Manual intensity (0-10):", self.intensity_slider)

        box.setLayout(layout)
        return box

    def _make_controls_group(self):
        box = QGroupBox("Controls")
        v = QVBoxLayout()

        h = QHBoxLayout()
        self.start_btn = QPushButton("Start Session")
        self.start_btn.clicked.connect(self.start_session)
        self.pause_btn = QPushButton("Pause Session")
        self.pause_btn.clicked.connect(self.pause_session)
        self.pause_btn.setEnabled(False)
        h.addWidget(self.start_btn)
        h.addWidget(self.pause_btn)

        v.addLayout(h)

        # Baseline button
        self.baseline_btn = QPushButton("Set Baseline (calm, 30s)")
        self.baseline_btn.clicked.connect(self.capture_baseline)
        v.addWidget(self.baseline_btn)

        # Logging and export
        self.log_checkbox = QCheckBox("Enable session logging")
        self.log_checkbox.setChecked(True)
        v.addWidget(self.log_checkbox)

        h2 = QHBoxLayout()
        self.export_btn = QPushButton("Export Log CSV")
        self.export_btn.clicked.connect(self.export_csv)
        self.load_btn = QPushButton("Load Log CSV")
        self.load_btn.clicked.connect(self.load_csv)
        h2.addWidget(self.export_btn)
        h2.addWidget(self.load_btn)
        v.addLayout(h2)

        box.setLayout(v)
        return box

    def _make_metrics_group(self):
        box = QGroupBox("Real-time Metrics")
        v = QVBoxLayout()

        font = QFont()
        font.setPointSize(12)
        self.hr_label = QLabel("HR: -- bpm")
        self.hr_label.setFont(font)
        self.gsr_label = QLabel("GSR: --")
        self.gsr_label.setFont(font)
        self.intensity_label = QLabel("Adaptive intensity: --")
        self.intensity_label.setFont(font)

        v.addWidget(self.hr_label)
        v.addWidget(self.gsr_label)
        v.addWidget(self.intensity_label)

        # Therapist notes
        self.notes = QTextEdit()
        self.notes.setPlaceholderText("Therapist / session notes here...")
        v.addWidget(self.notes)

        box.setLayout(v)
        return box

    def _make_plot_group(self):
        box = QGroupBox("Physiology Timeline")
        v = QVBoxLayout()

        self.fig = Figure(figsize=(5, 3))
        self.canvas = FigureCanvas(self.fig)
        self.ax_hr = self.fig.add_subplot(211)
        self.ax_gsr = self.fig.add_subplot(212)
        self.fig.tight_layout()

        v.addWidget(self.canvas)
        box.setLayout(v)
        return box

    def _make_exercises_group(self):
        box = QGroupBox("Guided Exercises & Instructions")
        v = QVBoxLayout()

        self.exercise_text = QTextEdit()
        self.exercise_text.setReadOnly(False)
        self.exercise_text.setPlainText(
            "Breathing exercise:\n1) Inhale 4s. Hold 4s. Exhale 6s. Repeat 5 times.\n\n"
            "Grounding (5-4-3-2-1):\nName 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste.\n\n"
            "Progressive muscle relaxation:\nTense and relax muscle groups from feet to head. Each group hold 5s."
        )

        h = QHBoxLayout()
        self.play_ex_btn = QPushButton("Start Guided Exercise")
        self.play_ex_btn.clicked.connect(self.start_guided_exercise)
        h.addWidget(self.play_ex_btn)

        self.export_notes_btn = QPushButton("Save Notes to Log")
        self.export_notes_btn.clicked.connect(self.save_notes_to_log)
        h.addWidget(self.export_notes_btn)

        v.addWidget(self.exercise_text)
        v.addLayout(h)
        box.setLayout(v)
        return box

    # -----------------------------
    # Session control handlers
    # -----------------------------
    def start_session(self):
        if self.session_active:
            QMessageBox.warning(self, "Session active", "A session is already active.")
            return

        self.session_active = True
        self.logging = self.log_checkbox.isChecked()
        self.session_start_time = datetime.utcnow()
        self.session_log = []

        # Clear buffers
        self.hr_buffer.clear(); self.gsr_buffer.clear(); self.time_buffer.clear()

        # Start sensor stream
        self.sensor.start()
        self.plot_timer.start()

        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.baseline_btn.setEnabled(True)

        # If baseline not set, set automatically as first reading after 3s
        QTimer.singleShot(3000, lambda: None)

    def pause_session(self):
        if not self.session_active:
            return
        self.sensor.stop()
        self.plot_timer.stop()
        self.session_active = False
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)

    def capture_baseline(self):
        # capture current average as baseline over 6 samples
        samples = []
        cnt = 6
        for _ in range(cnt):
            # grab latest buffers or use current sensor values
            if len(self.hr_buffer) > 0:
                hr = float(self.hr_buffer[-1])
                gsr = float(self.gsr_buffer[-1])
            else:
                hr, gsr = 70.0, 0.5
            samples.append((hr, gsr))
            time.sleep(0.2)

        avg_hr = sum(s[0] for s in samples) / cnt
        avg_gsr = sum(s[1] for s in samples) / cnt
        self.controller.set_baseline(avg_hr, avg_gsr)
        QMessageBox.information(self, "Baseline set", f"Baseline HR={avg_hr:.1f} bpm, GSR={avg_gsr:.2f}")

    # -----------------------------
    # Sensor data handling
    # -----------------------------
    def on_new_sensor_data(self, hr, gsr):
        now = datetime.utcnow()
        self.hr_buffer.append(hr)
        self.gsr_buffer.append(gsr)
        self.time_buffer.append(now)

        # Logging
        if self.logging and self.session_active:
            intensity = self.controller.current_intensity
            scenario = self.scenario_combo.currentText()
            log_row = {
                'timestamp': now.isoformat(),
                'scenario': scenario,
                'hr': hr,
                'gsr': gsr,
                'manual_intensity': int(self.intensity_slider.value()),
                'adaptive_intensity': int(intensity),
                'notes': self.notes.toPlainText()
            }
            self.session_log.append(log_row)

        # Update adaptive controller
        new_intensity = self.controller.update(hr, gsr)
        # If user has manual override (slider), we still show adaptive suggestion
        self.update_labels(hr, gsr, new_intensity)

        # Optionally, send intensity command to VR engine (placeholder)
        # send_to_vr_engine({'intensity': new_intensity})

    def update_labels(self, hr, gsr, intensity):
        self.hr_label.setText(f"HR: {hr:.1f} bpm")
        self.gsr_label.setText(f"GSR: {gsr:.2f}")
        self.intensity_label.setText(f"Adaptive intensity: {intensity}")

    # -----------------------------
    # Plotting
    # -----------------------------
    def update_plot(self):
        if len(self.time_buffer) == 0:
            return

        times = list(range(-len(self.time_buffer)+1, 1))
        hr = list(self.hr_buffer)
        gsr = list(self.gsr_buffer)

        self.ax_hr.clear()
        self.ax_gsr.clear()

        self.ax_hr.plot(times, hr)
        self.ax_hr.set_ylabel('HR (bpm)')
        self.ax_hr.grid(True)

        self.ax_gsr.plot(times, gsr)
        self.ax_gsr.set_ylabel('GSR (a.u.)')
        self.ax_gsr.grid(True)

        self.canvas.draw()

    # -----------------------------
    # Logging + I/O
    # -----------------------------
    def export_csv(self):
        if len(self.session_log) == 0:
            QMessageBox.information(self, "No logs", "No session logs to export.")
            return
        fname, _ = QFileDialog.getSaveFileName(self, "Save session log CSV", "session_log.csv", "CSV Files (*.csv)")
        if not fname:
            return
        df = pd.DataFrame(self.session_log)
        df.to_csv(fname, index=False)
        QMessageBox.information(self, "Saved", f"Session log saved to {fname}")

    def load_csv(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Load session CSV", "", "CSV Files (*.csv)")
        if not fname:
            return
        try:
            df = pd.read_csv(fname)
            # naive display in a message box (first rows)
            preview = df.head(10).to_string(index=False)
            QMessageBox.information(self, "Loaded CSV (preview)", preview)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load CSV: {e}")

    def save_notes_to_log(self):
        note = self.notes.toPlainText().strip()
        if not note:
            QMessageBox.information(self, "No notes", "Please enter some notes first.")
            return
        now = datetime.utcnow()
        self.session_log.append({
            'timestamp': now.isoformat(),
            'scenario': self.scenario_combo.currentText(),
            'hr': None,
            'gsr': None,
            'manual_intensity': int(self.intensity_slider.value()),
            'adaptive_intensity': self.controller.current_intensity,
            'notes': note
        })
        QMessageBox.information(self, "Saved", "Notes saved to session log")

    # -----------------------------
    # Guided exercise (simple timer-driven instructions)
    # -----------------------------
    def start_guided_exercise(self):
        steps = [
            ("Inhale", 4),
            ("Hold", 4),
            ("Exhale", 6),
        ]

        def run_steps():
            self.play_ex_btn.setEnabled(False)
            for name, sec in steps:
                self.exercise_text.append(f"{name} for {sec} seconds...")
                time.sleep(sec)
            self.exercise_text.append("Guided breathing complete.\n")
            self.play_ex_btn.setEnabled(True)

        threading.Thread(target=run_steps, daemon=True).start()


# -----------------------------
# Helpers & integration notes
# -----------------------------
def send_to_vr_engine(payload):
    """Placeholder function: implement communication to Unity/Unreal via websocket or TCP.
    Example: open a websocket and send JSON messages containing intensity, scenario, and control commands.
    """
    # Example pseudocode:
    # import websocket
    # ws = websocket.create_connection('ws://localhost:3456')
    # ws.send(json.dumps(payload))
    # ws.close()
    pass


# -----------------------------
# Main
# -----------------------------
if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = TherapyApp()
    w.show()
    sys.exit(app.exec())