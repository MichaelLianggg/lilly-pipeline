#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["PySide6-Essentials>=6.5", "paramiko>=3.0"]
# ///
"""G1 console: teleoperate and record, or deploy Psi-0, from one Linux PC wired to the G1.

    uv run console/g1_console.py          # from the repository root; uv fetches Python + deps

Every robot process runs in the tmux session ``g1`` on this PC (see g1ctl.py), so closing this
window does not stop the robot stack. The robot's PC2 runs the Dex1 gripper service and the
camera server; this console starts them over SSH (see pc2.py).
"""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
import struct
import subprocess
import sys
import threading
import time

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g1ctl  # noqa: E402
from g1ctl import CtlError  # noqa: E402
from pc2 import PC2, PC2Error  # noqa: E402

AUTO_CONFIRM_WINDOW_S = 15 * 60  # first builds and TensorRT engine builds can take several minutes
DEX1_FRESH_S = 1.0
TELEOP, DEPLOY = "teleop", "deploy"
_DEFAULT_PATHS = g1ctl.resolve_paths(g1ctl.DEFAULTS)

# (path inside the settings, label, kind). kind "path:<key>" = text field whose placeholder is the default path.
SETTINGS_SPEC = [
    (
        "Paths on this PC (empty = inside this repository)",
        [
            (("paths", "sonic_repo"), "SONIC repository (GR00T-WholeBodyControl)", "path:sonic"),
            (("paths", "psi_repo"), "Psi0 repository", "path:psi"),
            (("paths", "psi_python"), "Psi0 Python (.venv-psi, for the policy server)", "path:psi_python"),
            (("paths", "client_dir"), "Policy client directory (psi_rtc_sonic_client.py)", "path:client_dir"),
            (("paths", "client_python"), "Policy client Python (pyzmq, msgpack, cv2, websocket-client)", "path:client_python"),
            (("paths", "tensorrt_root"), "TensorRT_ROOT (for the controller)", "str"),
        ],
    ),
    (
        "Robot network",
        [
            (("robot", "iface"), "Interface (empty = auto-detect the wired one)", "str"),
            (("robot", "local_cidr"), "This PC's address on that interface", "str"),
            (("robot", "robot_ip"), "Robot IP (for ping)", "str"),
        ],
    ),
    (
        "Robot PC2: Dex1 gripper service and camera server",
        [
            (("pc2", "host"), "PC2 IP", "str"),
            (("pc2", "user"), "User", "str"),
            (("pc2", "password"), "Password (saved in plain text on this PC; empty = ask)", "password"),
            (("pc2", "key_file"), "Private key (optional)", "str"),
            (("pc2", "use_sudo"), "Run the gripper service with sudo", "bool"),
            (("pc2", "dex1_dir"), "Gripper service directory", "str"),
            (("pc2", "dex1_command"), "Gripper service start command", "str"),
            (("pc2", "camera_repo"), "GR00T-WholeBodyControl checkout on PC2 (camera server)", "str"),
            (("pc2", "camera_python"), "Camera Python on PC2 (relative to that checkout)", "str"),
        ],
    ),
    (
        "Camera (runs on PC2) — keep it identical between recording and deployment",
        [
            (("camera", "type"), "Type", ("choice", ["realsense", "zed", "oak", "oak_mono", "usb"])),
            (("camera", "device_id"), "Device ID (OAK MxID or ZED serial; RealSense always uses the first one)", "str"),
            (("camera", "fps"), "FPS", ("int", 1, 120)),
            (("camera", "port"), "Port", ("int", 1, 65535)),
        ],
    ),
    (
        "Controller (deploy.sh, input type zmq_manager) — keep it identical between recording and deployment",
        [
            (("controller", "model"), "--cp", "str"),
            (("controller", "obs_config"), "--obs-config", "str"),
            (("controller", "planner"), "--planner (empty = default)", "str"),
            (("controller", "motion_data"), "--motion-data (empty = default)", "str"),
            (("controller", "hand_type"), "--hand-type", ("choice", ["dex1", "dex3", "none"])),
            (("controller", "kp_scale"), "--motor-kp-scale", "str"),
            (("controller", "kd_scale"), "--motor-kd-scale", "str"),
            (("controller", "auto_confirm"), "Answer the deploy.sh [Y/n] prompt automatically", "bool"),
        ],
    ),
    (
        "PICO (teleop)",
        [(("pico", "display"), "PC Service display (empty = headless)", "str")],
    ),
    (
        "Recording (teleop)",
        [
            (("recorder", "output_dir"), "Output directory", "str"),
            (("recorder", "dataset_name"), "Session name (empty = timestamp)", "str"),
            (("recorder", "frequency"), "Sample rate (Hz) — the Psi-0 conversion needs 30", ("int", 1, 200)),
            (("recorder", "tts"), "Voice prompts (this PC's speaker)", "bool"),
        ],
    ),
    (
        "Psi-0 policy server (deploy)",
        [
            (("psi", "run_dir"), "Checkpoint run directory (contains argv.txt, run_config.json, checkpoints/)", "str"),
            (("psi", "ckpt_step"), "Checkpoint step", ("int", 0, 10_000_000)),
            (("psi", "trt_engine"), "TensorRT action-head engine (.plan; empty = PyTorch)", "str"),
            (("psi", "server_script"), "Server script (relative to the Psi0 repository)", "str"),
            (("psi", "port"), "Port", ("int", 1, 65535)),
            (("psi", "host"), "Bind address (127.0.0.1 = only this PC)", "str"),
            (("psi", "action_exec_horizon"), "Action execution horizon", ("int", 1, 100)),
            (("psi", "gpu"), "CUDA_VISIBLE_DEVICES", "str"),
        ],
    ),
    (
        "Policy client (deploy)",
        [(("client", "state_history"), "State history length", ("int", 1, 50))],
    ),
]

COLORS = {"off": "#9aa0a6", "ok": "#1e8e3e", "busy": "#f29900", "error": "#d93025", "info": "#1a73e8"}

CONTROLLER_TEXT = {
    "starting": ("busy", "Starting (build with just, then load models; the first build takes several minutes)"),
    "await_confirm": ("busy", "Waiting for deploy confirmation: check the controller log, then click Confirm deploy"),
    "waiting_robot": ("busy", "Waiting for robot state: check the cable and robot power"),
    "estop": ("error", "Emergency-stopped (damping)"),
    "error": ("error", "Stopped or error (damping), see the log"),
    "cancelled": ("off", "Deployment cancelled"),
}
CONTROLLER_TEXT_MODE = {
    TELEOP: {
        "ready": ("ok", "Ready (default pose): press A+B+X+Y on the PICO to start teleoperation"),
        "control": ("ok", "In control (teleop)"),
        "streaming": ("ok", "In control: following the PICO stream"),
    },
    DEPLOY: {
        "ready": ("ok", "Ready (default pose): click Stand up"),
        "control": ("info", "In control: the planner holds the robot standing; click ▶ Start policy"),
        "streaming": ("ok", "In control: following the Psi-0 policy"),
    },
}
RECORDER_TEXT = {
    "starting": ("busy", "Starting"),
    "waiting_controller": ("busy", "Waiting for controller data (port 5557)"),
    "idle": ("ok", "Ready: Left Grip + A on the PICO, or Start episode"),
    "waiting_data": ("busy", "Waiting for data (camera / PICO / controller)"),
    "recording": ("error", "● Recording"),
    "saving": ("busy", "Saving…"),
    "error": ("error", "Save failed, see the log"),
}
SERVER_TEXT = {
    "starting": ("busy", "Starting"),
    "loading": ("busy", "Loading the model (about a minute)…"),
    "ready": ("ok", "Ready, waiting for the policy client"),
    "serving": ("ok", "Serving the policy client"),
    "error": ("error", "Inference error, see the log"),
}
CLIENT_TEXT = {
    "starting": ("busy", "Starting (waiting for robot state from the controller, port 5557)"),
    "standby": ("busy", "Standby: the robot is still in its default pose"),
    "standing": ("info", "Standing: the planner holds the robot; click ▶ Start policy"),
    "streaming": ("ok", "● Psi-0 policy is driving the robot"),
    "holding": ("info", "HOLD: the planner keeps the robot standing; policy actions are ignored"),
    "resuming": ("busy", "Resuming: the policy takes over at its next action"),
    "camera_error": ("error", "No fresh camera image: check the camera row"),
    "closed": ("error", "Lost the policy server; the client stops"),
    "obs_failed": (
        "error",
        "Observation loop stopped (camera, robot state or server link): the client switched to Hold, the planner "
        "keeps the robot standing. Stop the policy, fix the cause (see the log), then start it again.",
    ),
}
CLIENT_LINK_TEXT = {
    "connecting": "connecting to the policy server",
    "connected": "connected, waiting for the first action",
    "waiting_state": "waiting for robot state",
    "receiving": "receiving actions",
}
LOG_SOURCES = [
    ("controller", "Controller"),
    ("pc2_camera", "Camera (on PC2)"),
    ("dex1_monitor", "Dex1 monitor"),
    ("pico_service", "PICO service"),
    ("streamer", "PICO stream"),
    ("recorder", "Recording"),
    ("keys", "Episode keys"),
    ("policy_server", "Psi-0 policy server"),
    ("policy_client", "Psi-0 policy client"),
]


def safety_checklist(mode):
    stop = "PICO A+B+X+Y, F12 here" if mode == TELEOP else "F12 here"
    return (
        "Before you continue, make sure:\n"
        "• the robot hangs on the gantry (or is held)\n"
        "• nobody and nothing is near the robot\n"
        "• someone can stop it right away (%s, or the hardware e-stop)" % stop
    )


def get_path(d, path):
    for key in path:
        d = d[key]
    return d


def set_path(d, path, value):
    for key in path[:-1]:
        d = d.setdefault(key, {})
    d[path[-1]] = value


def fmt_bytes(n):
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return "%.0f %s" % (n, unit)
        n /= 1024.0
    return "%.1f TB" % n


def read_frame(stream):
    """Read one [swap:u8][len:u32][jpeg] frame from the preview process."""

    def read_exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                raise EOFError("preview stream closed")
            buf += chunk
        return bytes(buf)

    swap, size = struct.unpack(">BI", read_exact(5))
    return (read_exact(size) if size else b""), swap


class Bridge(QObject):
    """Delivers results from worker threads to the GUI thread."""

    done = Signal(object, object, object)
    frame = Signal(bytes, int)
    preview_ended = Signal(str)


class StepRow(QFrame):
    def __init__(self, title):
        super().__init__()
        self.title = title
        self.setFrameShape(QFrame.StyledPanel)
        grid = QGridLayout(self)
        grid.setContentsMargins(10, 8, 10, 8)
        self.lamp = QLabel()
        self.lamp.setFixedSize(16, 16)
        self.name = QLabel(title)
        self.name.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(6)
        self.extra = QVBoxLayout()
        grid.addWidget(self.lamp, 0, 0, Qt.AlignTop)
        grid.addWidget(self.name, 0, 1)
        grid.addLayout(self.buttons, 0, 2, Qt.AlignRight)
        grid.addWidget(self.detail, 1, 1, 1, 2)
        grid.addLayout(self.extra, 2, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        self.set_state("off", "Not running")

    def set_index(self, index):
        self.name.setText("%d. %s" % (index, self.title))

    def add_button(self, text, slot, tooltip=""):
        btn = QPushButton(text)
        btn.clicked.connect(slot)
        btn.setToolTip(tooltip)
        self.buttons.addWidget(btn)
        return btn

    def set_state(self, color, text):
        self.lamp.setStyleSheet("background:%s; border-radius:8px;" % COLORS[color])
        self.detail.setText(text)


class Console(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("G1 Console — teleop & Psi-0 deploy")
        self.resize(1480, 940)
        self.settings = g1ctl.load_config()
        self.pc2 = PC2()
        self.bridge = Bridge()
        self.bridge.done.connect(self._dispatch)
        self.bridge.frame.connect(self._on_frame)
        self.bridge.preview_ended.connect(self._on_preview_ended)
        self.pool = ThreadPoolExecutor(max_workers=5)
        self.status = None
        self.status_error = ""
        self._status_busy = False
        self._logs_busy = False
        self._auto_confirm = None  # {"log": basename of the controller run's log, "deadline": t}
        self.pc2_state = None  # {"dex1": ..., "camera": ...} or {"error"}; None = not checked
        self._pc2_busy = False
        self._pc2_password = ""  # asked once per session when no password is saved
        self._preview_proc = None
        self._preview_stop = threading.Event()
        self._frames = 0
        self._frames_t0 = time.time()
        self._sessions = []
        self.setting_widgets = {}

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.addLayout(self._build_top())
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        root.addWidget(self.banner)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_steps())
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_logs(), "Logs")
        self.tabs.addTab(self._build_preview(), "Camera preview")
        self.tabs.addTab(self._build_data(), "Recordings")
        self.tabs.addTab(self._build_settings(), "Settings")
        splitter.addWidget(self.tabs)
        splitter.setSizes([780, 700])
        root.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        self.stop_all_btn = QPushButton("Stop all")
        self.stop_all_btn.clicked.connect(self.on_stop_all)
        bottom.addWidget(self.stop_all_btn)
        hint = QLabel(
            "F12 = E-STOP · F9 = Hold (deploy). Run <code>tmux attach -t g1</code> to watch each process. "
            "Closing this window does not stop anything."
        )
        hint.setStyleSheet("color:#5f6368;")
        bottom.addWidget(hint, 1)
        root.addLayout(bottom)

        QShortcut(QKeySequence("F12"), self, activated=self.on_estop, context=Qt.ApplicationShortcut)
        QShortcut(QKeySequence("F9"), self, activated=self.on_hold, context=Qt.ApplicationShortcut)

        self.set_mode(self.settings["ui"].get("mode", TELEOP), save=False)
        self.status_timer = QTimer(self, interval=1000, timeout=self.poll_status)
        self.status_timer.start()
        self.logs_timer = QTimer(self, interval=1500, timeout=self.poll_logs)
        self.logs_timer.start()
        self.pc2_timer = QTimer(self, interval=3000, timeout=self.poll_pc2)
        self.pc2_timer.start()
        self.poll_status()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    @property
    def mode(self):
        return self.settings["ui"].get("mode", TELEOP)

    def save_settings(self):
        self._read_settings_widgets()
        try:
            g1ctl.save_config(self.settings)
        except OSError as e:
            self.notify("Could not save settings: %s" % e)

    def _read_settings_widgets(self):
        self.settings["recorder"]["task_prompt"] = self.task_edit.text().strip()
        self.settings["client"]["instruction"] = self.instr_edit.text().strip()
        for path, (kind, widget) in self.setting_widgets.items():
            if kind == "str":
                value = widget.text().strip()
            elif kind == "bool":
                value = widget.isChecked()
            elif kind == "int":
                value = widget.value()
            else:
                value = widget.currentText()
            set_path(self.settings, path, value)

    def _cfg(self):
        """Current settings (form included), saved, as a copy safe to hand to a worker thread."""
        self.save_settings()
        return copy.deepcopy(self.settings)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_top(self):
        top = QHBoxLayout()
        box = QGroupBox("Mode")
        row = QHBoxLayout(box)
        self.mode_group = QButtonGroup(self)
        self.mode_teleop = QPushButton("Teleop && record")
        self.mode_deploy = QPushButton("Deploy Psi-0")
        for btn, mode in ((self.mode_teleop, TELEOP), (self.mode_deploy, DEPLOY)):
            btn.setCheckable(True)
            btn.setMinimumHeight(40)
            btn.setStyleSheet(
                "QPushButton{font-size:15px;padding:0 18px;}"
                "QPushButton:checked{background:#1a73e8;color:white;font-weight:bold;}"
            )
            btn.clicked.connect(lambda _=False, m=mode: self.set_mode(m))
            self.mode_group.addButton(btn)
            row.addWidget(btn)
        self.host_label = QLabel("This PC: —")
        self.host_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.host_label.setStyleSheet("font-size:13px; padding-left:12px;")
        row.addWidget(self.host_label, 1)
        check_btn = QPushButton("Check setup")
        check_btn.setToolTip("Lists what is missing on this PC and on PC2 (venvs, build tools, models, services)")
        check_btn.clicked.connect(self.on_check_setup)
        row.addWidget(check_btn)
        top.addWidget(box, 1)

        self.estop_btn = QPushButton("E-STOP (O)\nF12")
        self.estop_btn.setMinimumSize(190, 76)
        self.estop_btn.clicked.connect(self.on_estop)
        self.estop_btn.setToolTip(
            "Sends O to the controller: it sends a damping command and exits. The robot goes limp and falls "
            "unless supported. The policy client is stopped as well.\n"
            "This does not replace the hardware e-stop."
        )
        self.estop_btn.setStyleSheet(
            "QPushButton{background:#d93025;color:white;font-size:20px;font-weight:bold;border-radius:8px;}"
            "QPushButton:pressed{background:#a50e0e;}"
        )
        top.addWidget(self.estop_btn)
        return top

    def _build_steps(self):
        wrap = QWidget()
        self.steps_col = QVBoxLayout(wrap)
        self.steps_col.setSpacing(8)

        self.row_net = StepRow("Robot network")
        self.net_btn = self.row_net.add_button("Configure interface", self.on_net_up)

        self.row_dex1 = StepRow("Dex1 grippers (gripper service on PC2)")
        self.dex1_svc_start = self.row_dex1.add_button(
            "Start service", self.on_dex1_service_start, "SSH to PC2 and start the gripper server"
        )
        self.dex1_svc_stop = self.row_dex1.add_button("Stop service", self.on_dex1_service_stop)
        self.dex1_check = self.row_dex1.add_button(
            "Check", lambda: self.start("dex1_monitor"), "Listen to rt/dex1/{left,right}/state on the robot network"
        )

        self.row_cam = StepRow("Camera (camera server on PC2)")
        self.cam_start = self.row_cam.add_button("Start", self.on_camera_start, "SSH to PC2 and start the camera server")
        self.cam_stop = self.row_cam.add_button("Stop", self.on_camera_stop)

        self.row_pico = StepRow("PICO service (XRoboToolkit PC Service)")
        self.pico_start = self.row_pico.add_button("Start", lambda: self.start("pico_service"))
        self.pico_stop = self.row_pico.add_button("Stop", lambda: self.stop("pico_service"))

        self.row_streamer = StepRow("PICO stream")
        self.streamer_start = self.row_streamer.add_button("Start", lambda: self.start("streamer"))
        self.streamer_stop = self.row_streamer.add_button("Stop", lambda: self.stop("streamer"))

        self.row_server = StepRow("Psi-0 policy server")
        self.server_start = self.row_server.add_button("Start", lambda: self.start("policy_server"))
        self.server_stop = self.row_server.add_button("Stop", self.on_stop_server)

        self.row_ctrl = StepRow("Controller (SONIC whole-body)")
        self.ctrl_start = self.row_ctrl.add_button("Start", self.on_start_controller)
        self.ctrl_confirm = self.row_ctrl.add_button(
            "Confirm deploy", self.on_confirm_deploy, "Answers Y to deploy.sh's 'Proceed with deployment?' prompt"
        )
        self.ctrl_stand = self.row_ctrl.add_button(
            "Stand up",
            self.on_stand_up,
            "Start control: the robot leaves its default pose and the planner keeps it standing "
            "(like ']' in the official flow). The policy does not run yet.",
        )
        self.ctrl_stop = self.row_ctrl.add_button("Stop", self.on_stop_controller)

        self.row_rec = StepRow("Recording")
        self.rec_start = self.row_rec.add_button("Start", self.on_start_recorder)
        self.rec_stop = self.row_rec.add_button("Stop", self.on_stop_recorder)
        task_row = QHBoxLayout()
        task_row.addWidget(QLabel("Task prompt"))
        self.task_edit = QLineEdit(self.settings["recorder"]["task_prompt"])
        self.task_edit.setToolTip(
            "Written into the dataset; at deployment, use the same text as the instruction. "
            "Restart the recorder for a change to take effect."
        )
        task_row.addWidget(self.task_edit, 1)
        self.row_rec.extra.addLayout(task_row)
        ep_row = QHBoxLayout()
        self.ep_toggle = QPushButton("● Start episode")
        self.ep_toggle.clicked.connect(lambda: self.episode("toggle"))
        self.ep_discard = QPushButton("Discard episode")
        self.ep_discard.clicked.connect(lambda: self.episode("discard"))
        self.ep_discard.setToolTip("Flags the current episode as discarded (still saved; filtered in post-processing)")
        ep_row.addWidget(self.ep_toggle)
        ep_row.addWidget(self.ep_discard)
        ep_row.addStretch(1)
        self.row_rec.extra.addLayout(ep_row)

        self.row_policy = StepRow("Policy")
        self.policy_start = self.row_policy.add_button(
            "▶ Start policy",
            self.on_start_policy,
            "The robot follows Psi-0 from the next action (like Enter in the official flow); also resumes after Hold",
        )
        self.policy_hold = self.row_policy.add_button(
            "Hold (F9)", self.on_hold, "The planner keeps the robot standing; policy actions are ignored"
        )
        self.policy_stop = self.row_policy.add_button(
            "Stop policy", self.on_stop_policy, "Stops the client; once in control it sends stop: the robot goes limp"
        )
        instr_row = QHBoxLayout()
        instr_row.addWidget(QLabel("Instruction"))
        self.instr_edit = QLineEdit(self.settings["client"]["instruction"])
        self.instr_edit.setPlaceholderText("Task text exactly as in the training data")
        self.instr_edit.setToolTip(
            "Used when the policy client starts (at Stand up); stop the policy and stand up again to change it"
        )
        instr_row.addWidget(self.instr_edit, 1)
        self.row_policy.extra.addLayout(instr_row)

        self.mode_rows = {
            TELEOP: [self.row_net, self.row_dex1, self.row_cam, self.row_pico, self.row_streamer, self.row_ctrl, self.row_rec],
            DEPLOY: [self.row_net, self.row_dex1, self.row_cam, self.row_server, self.row_ctrl, self.row_policy],
        }
        self.all_rows = []
        for rows in self.mode_rows.values():
            for r in rows:
                if r not in self.all_rows:
                    self.all_rows.append(r)
        for r in self.all_rows:
            self.steps_col.addWidget(r)
        self.steps_col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(wrap)
        return scroll

    def set_mode(self, mode, save=True):
        if mode not in (TELEOP, DEPLOY):
            mode = TELEOP
        self.settings["ui"]["mode"] = mode
        (self.mode_teleop if mode == TELEOP else self.mode_deploy).setChecked(True)
        rows = self.mode_rows[mode]
        for r in self.all_rows:
            self.steps_col.removeWidget(r)
            r.setVisible(r in rows)
        for i, r in enumerate(rows):
            self.steps_col.insertWidget(i, r)
            r.set_index(i + 1)
        self.ctrl_stand.setVisible(mode == DEPLOY)
        if save:
            self.save_settings()
            self._show_log("controller" if mode == TELEOP else "policy_server", switch_tab=False)
        self.update_ui()

    def _build_logs(self):
        w = QWidget()
        col = QVBoxLayout(w)
        row = QHBoxLayout()
        self.log_combo = QComboBox()
        for key, title in LOG_SOURCES:
            self.log_combo.addItem(title, key)
        self.log_combo.currentIndexChanged.connect(lambda: self.poll_logs(force=True))
        self.log_follow = QCheckBox("Auto-refresh")
        self.log_follow.setChecked(True)
        self.log_quiet = QCheckBox("Hide per-step lines")
        self.log_quiet.setChecked(True)
        self.log_quiet.setToolTip("Hides the lines printed for every action / observation (they stay in the log file)")
        self.log_quiet.stateChanged.connect(lambda: self.poll_logs(force=True))
        self.log_path_label = QLabel()
        self.log_path_label.setStyleSheet("color:#5f6368;")
        self.log_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.log_combo)
        row.addWidget(self.log_follow)
        row.addWidget(self.log_quiet)
        row.addWidget(self.log_path_label, 1)
        col.addLayout(row)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Monospace")
        font.setStyleHint(QFont.TypeWriter)
        self.log_view.setFont(font)
        col.addWidget(self.log_view, 1)
        return w

    def _build_preview(self):
        w = QWidget()
        col = QVBoxLayout(w)
        row = QHBoxLayout()
        self.preview_btn = QPushButton("Start preview")
        self.preview_btn.clicked.connect(self.toggle_preview)
        self.preview_info = QLabel(
            "Shows the PC2 camera server's ego view at about 8 fps. Check that the view matches the training data "
            "(camera mount and pitch)."
        )
        self.preview_info.setWordWrap(True)
        self.preview_info.setStyleSheet("color:#5f6368;")
        row.addWidget(self.preview_btn)
        row.addWidget(self.preview_info, 1)
        col.addLayout(row)
        self.preview_label = QLabel("No preview")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(320, 240)
        self.preview_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview_label.setStyleSheet("background:#202124; color:#bdc1c6;")
        col.addWidget(self.preview_label, 1)
        return w

    def _build_data(self):
        w = QWidget()
        col = QVBoxLayout(w)
        row = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_sessions)
        open_btn = QPushButton("Open folder")
        open_btn.clicked.connect(self.open_session_folder)
        convert_btn = QPushButton("Copy conversion command")
        convert_btn.setToolTip("Psi-0 data conversion + statistics for the selected session (README Step 2.2)")
        convert_btn.clicked.connect(self.copy_convert_cmd)
        self.data_root = QLabel()
        self.data_root.setStyleSheet("color:#5f6368;")
        self.data_root.setTextInteractionFlags(Qt.TextSelectableByMouse)
        for b in (refresh, open_btn, convert_btn):
            row.addWidget(b)
        row.addWidget(self.data_root, 1)
        col.addLayout(row)
        self.sessions_table = QTableWidget(0, 7)
        self.sessions_table.setHorizontalHeaderLabels(["Session", "Episodes", "Discarded", "Frames", "FPS", "Size", "Modified"])
        self.sessions_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.sessions_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.sessions_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sessions_table.setSelectionBehavior(QTableWidget.SelectRows)
        col.addWidget(self.sessions_table, 1)
        return w

    def _build_settings(self):
        inner = QWidget()
        col = QVBoxLayout(inner)
        for title, fields in SETTINGS_SPEC:
            box = QGroupBox(title)
            form = QFormLayout(box)
            for path, label, kind in fields:
                value = get_path(self.settings, path)
                if isinstance(kind, str) and (kind in ("str", "password") or kind.startswith("path:")):
                    widget = QLineEdit(str(value))
                    if kind == "password":
                        widget.setEchoMode(QLineEdit.Password)
                    if kind.startswith("path:"):
                        widget.setPlaceholderText(_DEFAULT_PATHS[kind[5:]])
                    key = "str"
                elif kind == "bool":
                    widget = QCheckBox()
                    widget.setChecked(bool(value))
                    key = "bool"
                elif kind[0] == "int":
                    widget = QSpinBox()
                    widget.setRange(kind[1], kind[2])
                    widget.setValue(int(value))
                    key = "int"
                else:
                    widget = QComboBox()
                    widget.addItems(kind[1])
                    widget.setCurrentText(str(value))
                    key = "choice"
                self.setting_widgets[path] = (key, widget)
                form.addRow(label, widget)
            col.addWidget(box)
        note = QLabel(
            "Settings are saved in %s (also read by <code>python3 console/g1ctl.py</code>). Changes apply to "
            "components started afterwards; restart running components to apply them." % g1ctl.SETTINGS_PATH
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#5f6368;")
        col.addWidget(note)
        save = QPushButton("Save settings")
        save.clicked.connect(self.on_save_settings)
        col.addWidget(save)
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        return scroll

    # ------------------------------------------------------------------
    # Worker plumbing
    # ------------------------------------------------------------------
    def submit(self, fn, on_done=None):
        def task():
            try:
                result, error = fn(), None
            except Exception as e:  # delivered to the GUI thread
                result, error = None, e
            self.bridge.done.emit(on_done, result, error)

        self.pool.submit(task)

    def _dispatch(self, callback, result, error):
        if callback:
            callback(result, error)
        elif error:
            self.show_error(str(error))

    def show_error(self, text):
        self.statusBar().showMessage("Error: " + text.splitlines()[0], 15000)
        QMessageBox.warning(self, "Action failed", text)

    def notify(self, text):
        self.statusBar().showMessage(text, 8000)

    def _ask(self, title, text, icon=QMessageBox.Warning):
        box = QMessageBox(icon, title, text, QMessageBox.Yes | QMessageBox.Cancel, self)
        box.setDefaultButton(QMessageBox.Cancel)
        return box.exec() == QMessageBox.Yes

    # ------------------------------------------------------------------
    # Status polling
    # ------------------------------------------------------------------
    def poll_status(self):
        if self._status_busy:
            return
        self._status_busy = True
        cfg = copy.deepcopy(self.settings)

        def done(result, error):
            self._status_busy = False
            if error:
                self.status, self.status_error = None, str(error)
            else:
                self.status, self.status_error = result, ""
                self._maybe_auto_confirm()
            self.update_ui()

        self.submit(lambda: g1ctl.status(cfg), done)

    def comp(self, name):
        if not self.status:
            return {"running": False, "window": False, "phase": "off", "exit_code": None, "log": ""}
        return self.status["components"][name]

    def update_ui(self):
        s = self.status
        mode = self.mode
        self._update_banner(s)
        buttons = (
            self.net_btn,
            self.dex1_svc_start,
            self.dex1_svc_stop,
            self.dex1_check,
            self.cam_start,
            self.cam_stop,
            self.pico_start,
            self.pico_stop,
            self.streamer_start,
            self.streamer_stop,
            self.server_start,
            self.server_stop,
            self.ctrl_start,
            self.ctrl_confirm,
            self.ctrl_stand,
            self.ctrl_stop,
            self.rec_start,
            self.rec_stop,
            self.ep_toggle,
            self.ep_discard,
            self.policy_start,
            self.policy_hold,
            self.policy_stop,
            self.stop_all_btn,
        )
        if s is None:
            for btn in buttons:
                btn.setEnabled(False)
            for row in self.all_rows:
                row.set_state("off", "—")
            self.host_label.setText("This PC: —")
            return
        self.stop_all_btn.setEnabled(True)
        self._update_host(s)
        self._update_net(s)
        self._update_dex1(s)
        self._update_camera(s)
        self._update_controller(s, mode)
        if mode == TELEOP:
            self._update_pico(s)
            self._update_streamer(s)
            self._update_recorder(s)
        else:
            self._update_server(s)
            self._update_policy(s)

    def _set_banner(self, text, color):
        self.banner.setText(text)
        fg = "white" if color == "error" else "black"
        self.banner.setStyleSheet("background:%s; color:%s; padding:8px; font-weight:bold;" % (COLORS[color], fg))
        self.banner.setVisible(True)

    def _update_banner(self, s):
        if s is None:
            if self.status_error:
                self._set_banner("⚠ Cannot read the local status: %s" % self.status_error, "error")
            else:
                self.banner.setVisible(False)
            return
        if s.get("external_controller"):
            self._set_banner(
                "⚠ A controller this console did not start is running (g1_deploy_onnx_ref, pid %d). Only one "
                "controller may drive the robot; stop it first." % s["external_controller"],
                "error",
            )
        elif self.comp("controller")["running"] and not s["net"]["carrier"]:
            self._set_banner("⚠ The controller is running, but the robot interface has no link.", "busy")
        elif self.mode == DEPLOY and s.get("teleop_running"):
            self._set_banner(
                "⚠ Teleop components are running (%s). Stop them before starting the policy: the PICO stream "
                "drives the same controller port." % ", ".join(s["teleop_running"]),
                "busy",
            )
        elif self.mode == TELEOP and s.get("deploy_running"):
            self._set_banner(
                "⚠ Psi-0 components are running (%s). Stop the policy before teleoperating: the policy client "
                "drives the same controller port." % ", ".join(s["deploy_running"]),
                "busy",
            )
        else:
            self.banner.setVisible(False)

    def _exited_text(self, c):
        return "Exited (code %s), see the log" % c["exit_code"]

    def _update_host(self, s):
        ips = [a for a in s["ips"] if a["iface"] != s["net"]["iface"]]
        preferred = [a for a in ips if a["iface"].startswith("wl")] or ips
        text = "This PC: <b>%s</b>" % s["host"]
        if preferred:
            ip = preferred[0]["cidr"].split("/")[0]
            if self.mode == TELEOP:
                text += " · PC Service IP for the PICO: <b>%s</b> (%s)" % (ip, preferred[0]["iface"])
            else:
                text += " · %s (%s)" % (ip, preferred[0]["iface"])
        self.host_label.setText(text)
        self.host_label.setToolTip("\n".join("%s  %s" % (a["iface"], a["cidr"]) for a in s["ips"]))

    def _update_net(self, s):
        n = s["net"]
        auto = " (auto-detected)" if n.get("auto") else ""
        if not n["iface"]:
            self.row_net.set_state("error", "No wired interface found: connect the robot cable, or set it under Settings")
        elif not n["exists"]:
            self.row_net.set_state("error", "Interface %s does not exist; change it under Settings" % n["iface"])
        elif not n["carrier"]:
            self.row_net.set_state("error", "%s%s has no link (check the cable and robot power)" % (n["iface"], auto))
        elif not n["ipv4"]:
            self.row_net.set_state(
                "busy", "%s%s has a link but no IP address: click Configure interface" % (n["iface"], auto)
            )
        elif n["robot_ping"] is False:
            self.row_net.set_state(
                "busy", "%s%s · %s · robot %s not responding" % (n["iface"], auto, ", ".join(n["ipv4"]), n["robot_ip"])
            )
        else:
            self.row_net.set_state(
                "ok", "%s%s · %s · robot %s reachable" % (n["iface"], auto, ", ".join(n["ipv4"]), n["robot_ip"])
            )
        self.net_btn.setEnabled(n["exists"])

    def _dex1_fresh(self, side):
        v = ((self.status or {}).get("dex1") or {}).get(side)
        return bool(v) and v["age"] < DEX1_FRESH_S

    def _dex1_ok(self):
        return self._dex1_fresh("left") and self._dex1_fresh("right")

    def _pc2_part(self, key):
        """PC2 state of 'dex1' or 'camera': a dict, {"error": ...}, or None (not checked)."""
        if self.pc2_state is None:
            return None
        if self.pc2_state.get("error"):
            return {"error": self.pc2_state["error"]}
        return self.pc2_state.get(key)

    def _pc2_running(self, key):
        part = self._pc2_part(key)
        return bool(part and part.get("running"))

    def _pc2_unchecked_text(self, s):
        if not s["net"]["carrier"]:
            return "PC2: unknown (robot interface has no link)"
        if not self.settings["pc2"].get("password") and not self._pc2_password:
            return "PC2: not checked (no PC2 password saved; Start asks for it)"
        return "PC2: checking…"

    def _update_dex1(self, s):
        hand = self.settings["controller"]["hand_type"]
        c = self.comp("dex1_monitor")
        d = s.get("dex1") or {}
        svc = self._pc2_part("dex1")
        if hand != "dex1":
            self.row_dex1.set_state("off", "Not used (hand type: %s)" % hand)
            for btn in (self.dex1_svc_start, self.dex1_svc_stop, self.dex1_check):
                btn.setEnabled(False)
            return

        if svc is None:
            svc_text = self._pc2_unchecked_text(s)
        elif svc.get("error"):
            svc_text = "PC2: %s" % svc["error"]
        elif svc["running"]:
            svc_text = "Service on PC2: running (pid %s)" % ", ".join(str(p["pid"]) for p in svc["processes"])
        else:
            svc_text = "Service on PC2: not running. Click Start service."

        if c["running"]:
            parts = []
            for side in ("left", "right"):
                v = d.get(side)
                if not v:
                    parts.append("%s: no data" % side)
                elif v["age"] >= DEX1_FRESH_S:
                    parts.append("%s: stale (%.0f s)" % (side, v["age"]))
                else:
                    parts.append("%s: q=%s" % (side, "?" if v["q"] is None else "%.2f" % v["q"]))
            state_text = "Gripper state: " + " · ".join(parts)
            if not self._dex1_ok():
                state_text += " (the grippers will not move; gripper data would be 0)"
        elif c["window"]:
            state_text = "Gripper state check " + self._exited_text(c).lower()
        else:
            state_text = "Gripper state: not checked (starts with the controller, or click Check)"

        if self._pc2_running("dex1") and self._dex1_ok():
            color = "ok"
        elif (svc and (svc.get("error") or not svc.get("running"))) or (c["running"] and not self._dex1_ok()):
            color = "error"
        else:
            color = "busy"
        self.row_dex1.set_state(color, svc_text + "\n" + state_text)
        self.dex1_svc_start.setEnabled(s["net"]["carrier"] and not self._pc2_running("dex1") and not self._pc2_busy)
        self.dex1_svc_stop.setEnabled(self._pc2_running("dex1") and not self._pc2_busy)
        self.dex1_check.setEnabled(not c["running"])

    def _update_camera(self, s):
        cam = s["camera"]
        part = self._pc2_part("camera")
        where = "%s:%d" % (cam["host"], cam["port"])
        cam_cfg = self.settings["camera"]
        what = "%s, %d fps" % (cam_cfg["type"], cam_cfg["fps"])
        if cam["reachable"]:
            color, text = "ok", "Streaming from PC2 (%s · %s)" % (where, what)
        elif part is None:
            color, text = "off", self._pc2_unchecked_text(s)
        elif part.get("error"):
            color, text = "error", "PC2: %s" % part["error"]
        elif part["running"]:
            phase = part.get("phase")
            if phase == "error":
                color, text = "error", "Camera initialization failed on PC2, see Logs > Camera (on PC2)"
            elif phase == "retrying":
                color, text = "busy", "Camera initialization failed, retrying (is the camera plugged into PC2?)"
            else:
                color, text = "busy", "Starting on PC2 (%s)" % what
        else:
            color, text = "off", "Not running on PC2. Click Start."
        self.row_cam.set_state(color, text)
        busy = self._pc2_busy
        self.cam_start.setEnabled(s["net"]["carrier"] and not self._pc2_running("camera") and not cam["reachable"] and not busy)
        self.cam_stop.setEnabled(self._pc2_running("camera") and not busy)

    def _update_pico(self, s):
        c = self.comp("pico_service")
        peers = s["pico"]["headset_peers"]
        if c["running"]:
            if c["phase"] != "listening":
                self.row_pico.set_state("busy", "Starting")
            elif peers:
                self.row_pico.set_state("ok", "Headset connected: %s" % ", ".join(peers))
            else:
                self.row_pico.set_state(
                    "busy", "Waiting for the headset: enter the PC Service IP shown above in XRoboToolkit on the PICO"
                )
        elif c["window"]:
            self.row_pico.set_state("error", self._exited_text(c))
        else:
            self.row_pico.set_state("off", "Not running")
        self.pico_start.setEnabled(not c["running"])
        self.pico_stop.setEnabled(c["window"])

    def _update_streamer(self, s):
        c = self.comp("streamer")
        if c["running"]:
            if c["phase"] == "publishing":
                self.row_streamer.set_state("ok", "Streaming (port 5556)")
            else:
                self.row_streamer.set_state("busy", "Starting (needs a connected PICO service)")
        elif c["window"]:
            self.row_streamer.set_state("error", self._exited_text(c))
        else:
            self.row_streamer.set_state("off", "Not running")
        self.streamer_start.setEnabled(not c["running"] and not self.comp("policy_client")["running"])
        self.streamer_stop.setEnabled(c["window"])

    def _controller_text(self, phase, mode):
        return CONTROLLER_TEXT_MODE[mode].get(phase) or CONTROLLER_TEXT.get(phase)

    def _update_controller(self, s, mode):
        c = self.comp("controller")
        problems = s.get("controller_problems") or []
        known = self._controller_text(c["phase"], mode)
        if c["running"]:
            color, text = known or ("busy", c["phase"])
            if c["phase"] == "await_confirm" and self._auto_confirm:
                text = "Answering the deploy prompt automatically…"
        elif known and c["window"]:
            color, text = known
            text += " (process exited)"
        elif c["window"]:
            color, text = "error", self._exited_text(c)
        elif problems:
            color, text = "error", "Cannot start:\n• " + "\n• ".join(problems)
        else:
            color, text = "off", "Not running · interface %s" % (s["net"]["iface"] or "?")
        if mode == DEPLOY and c["running"] and c["phase"] == "ready" and self.comp("policy_server")["phase"] not in (
            "ready",
            "serving",
        ):
            color, text = "ok", "Ready (default pose): start the policy server before Stand up"
        self.row_ctrl.set_state(color, text)
        self.ctrl_start.setEnabled(not c["running"] and not s.get("external_controller") and not problems)
        self.ctrl_confirm.setEnabled(c["running"] and c["phase"] == "await_confirm")
        self.ctrl_confirm.setStyleSheet("background:#f29900;font-weight:bold;" if self.ctrl_confirm.isEnabled() else "")
        cli = self.comp("policy_client")
        self.ctrl_stand.setEnabled(
            mode == DEPLOY
            and c["running"]
            and c["phase"] == "ready"
            and self.comp("policy_server")["phase"] in ("ready", "serving")
            and not self.comp("streamer")["running"]
            and (not cli["running"] or cli["phase"] in ("starting", "standby"))
        )
        self.ctrl_stand.setStyleSheet(
            "background:#1a73e8;color:white;font-weight:bold;" if self.ctrl_stand.isEnabled() else ""
        )
        self.ctrl_stop.setEnabled(c["window"])

    def _update_recorder(self, s):
        c = self.comp("recorder")
        rec = s["recorder"]
        session = ""
        if rec.get("session_dir"):
            session = " · session %s · %s episodes saved (%s discarded)" % (
                rec.get("name", ""),
                rec.get("episodes", 0),
                rec.get("discarded", 0),
            )
        if c["running"]:
            color, text = RECORDER_TEXT.get(c["phase"], ("busy", c["phase"]))
            if c["phase"] == "recording" and rec.get("episode_index") is not None:
                text += " episode %d" % rec["episode_index"]
            if c["phase"] == "waiting_data" and rec.get("missing"):
                hints = {
                    "robot_state": "robot state (available after A+B+X+Y starts teleoperation)",
                    "image": "camera image (check the camera row)",
                }
                text = "Waiting for data, missing: " + "; ".join(hints.get(k, k) for k in rec["missing"])
            self.row_rec.set_state(color, text + session)
        elif c["window"]:
            self.row_rec.set_state("error", self._exited_text(c) + session)
        else:
            self.row_rec.set_state("off", "Not running")
        recording = c["running"] and c["phase"] == "recording"
        self.rec_start.setEnabled(not c["running"])
        self.rec_stop.setEnabled(c["window"])
        self.ep_toggle.setText("■ Stop and save episode" if recording else "● Start episode")
        self.ep_toggle.setEnabled(c["running"] and c["phase"] in ("idle", "recording", "waiting_data"))
        self.ep_discard.setEnabled(recording)

    def _update_server(self, s):
        c = self.comp("policy_server")
        ck = s.get("checkpoint") or {}
        where = "%s · step %s" % (ck.get("run_dir") or "(run directory not set)", ck.get("ckpt_step"))
        problems = c.get("problems") or []
        if c["running"]:
            color, text = SERVER_TEXT.get(c["phase"], ("busy", c["phase"]))
            if c.get("latency_ms") is not None:
                text += " · inference %d ms" % c["latency_ms"]
            if c.get("trt") == "on":
                text += " · TensorRT"
            elif c.get("trt") == "fallback":
                color = "busy" if color == "ok" else color
                text += (
                    "\n⚠ TensorRT engine not used: this instruction's length differs from the engine's, so the "
                    "action head runs in PyTorch. Rebuild the engine with this instruction."
                )
            if c.get("over_budget"):
                color = "busy" if color == "ok" else color
                text += (
                    "\n⚠ Inference is slower than the RTC delay the model was trained with (max_delay); the server "
                    "clamps it, so motion may jump at chunk switches. Check the GPU load (nvidia-smi)."
                )
        elif c["window"]:
            color, text = "error", self._exited_text(c)
        elif problems:
            color, text = "error", "Cannot start:\n• " + "\n• ".join(problems)
        else:
            color, text = "off", "Not running"
        self.row_server.set_state(color, "%s\n%s" % (text, where))
        self.server_start.setEnabled(not c["running"] and not problems)
        self.server_stop.setEnabled(c["window"])

    def _update_policy(self, s):
        c = self.comp("policy_client")
        if c["running"]:
            color, text = CLIENT_TEXT.get(c["phase"], ("busy", c["phase"]))
            if c["phase"] in ("streaming", "resuming") and c.get("action_hz"):
                text += " · %.1f actions/s" % c["action_hz"]
            if c["phase"] in ("standby", "standing", "holding") and c.get("link") in CLIENT_LINK_TEXT:
                text += " · " + CLIENT_LINK_TEXT[c["link"]]
        elif c["window"]:
            color, text = "error", self._exited_text(c) + " (if the robot was in control, the client sent stop: damping)"
        else:
            color, text = "off", "Not running: click Stand up in the controller row"
        self.row_policy.set_state(color, text)
        self.policy_start.setEnabled(c["running"] and c["phase"] in ("standing", "holding"))
        self.policy_start.setText("▶ Resume policy" if c["phase"] == "holding" else "▶ Start policy")
        self.policy_start.setStyleSheet(
            "background:#1e8e3e;color:white;font-weight:bold;" if self.policy_start.isEnabled() else ""
        )
        self.policy_hold.setEnabled(c["running"] and c["phase"] in ("streaming", "resuming"))
        self.policy_stop.setEnabled(c["window"])

    # ------------------------------------------------------------------
    # Component actions
    # ------------------------------------------------------------------
    def start(self, name, then=None):
        cfg = self._cfg()

        def done(result, error):
            if error:
                self.show_error("Could not start %s:\n%s" % (name, error))
            else:
                self.notify("Started %s" % name)
                if result.get("warning"):
                    self.show_error(result["warning"])
                if then:
                    then(result)
            self.poll_status()

        self.notify("Starting %s…" % name)
        self.submit(lambda: g1ctl.start_component(cfg, name), done)

    def stop(self, name):
        def done(result, error):
            if error:
                self.show_error("Could not stop %s: %s" % (name, error))
            elif not result.get("stopped"):
                self.show_error(result.get("note", "%s did not stop" % name))
            else:
                self.notify("Stopped %s %s" % (name, result.get("note", "")))
            self.poll_status()

        self.notify("Stopping %s…" % name)
        self.submit(lambda: g1ctl.stop_component(name), done)

    def on_stop_server(self):
        if self.comp("policy_client")["running"] and not self._ask(
            "Stop policy server",
            "The policy client is running. Without the server it loses its connection and sends stop: the "
            "robot goes limp.\n\nStop the server anyway?",
        ):
            return
        self.stop("policy_server")

    def on_start_controller(self):
        self._read_settings_widgets()  # use what the form shows, even if not saved yet
        s, mode = self.status, self.mode
        auto = self.settings["controller"]["auto_confirm"]
        notes = []
        if not s["net"]["carrier"]:
            notes.append("• The robot interface has no link; the controller will wait for robot state.")
        if self.settings["controller"]["hand_type"] == "dex1" and not self._pc2_running("dex1"):
            notes.append("• The Dex1 gripper service on PC2 is not running; the grippers will not move.")
        if mode == TELEOP and not self.comp("streamer")["running"]:
            notes.append("• The PICO stream is not running.")
        if mode == DEPLOY and s.get("teleop_running"):
            notes.append("• Teleop components are running: %s." % ", ".join(s["teleop_running"]))
        text = "Runs gear_sonic_deploy/deploy.sh on this PC, interface %s (input type zmq_manager).\n\n" % s["net"]["iface"]
        if auto:
            text += (
                "The deploy.sh [Y/n] prompt will be answered automatically. As soon as the build finishes and "
                "robot state arrives, the robot moves to its default pose (about 3 s); the grippers close, "
                "then open.%s\n\n" % (" The policy does not run until you click Start policy." if mode == DEPLOY else "")
            ) + safety_checklist(mode)
        else:
            text += "It stops at the deploy prompt; the robot does not move until you click Confirm deploy."
        if notes:
            text += "\n\nNote:\n" + "\n".join(notes)
        if not self._ask("Start controller", text, QMessageBox.Warning if auto else QMessageBox.Question):
            return

        def started(result):
            if auto:
                self._auto_confirm = {
                    "log": os.path.basename(result.get("log", "")),
                    "deadline": time.time() + AUTO_CONFIRM_WINDOW_S,
                }
            self._show_log("controller")

        self.start("controller", then=started)

    def _maybe_auto_confirm(self):
        """Answer deploy.sh's prompt once, only for the controller run this console started."""
        ac = self._auto_confirm
        if not ac:
            return
        c = self.comp("controller")
        if time.time() > ac["deadline"]:
            self._auto_confirm = None
            return
        if os.path.basename(c.get("log", "")) != ac["log"]:
            return  # a status from before this run started; wait for a fresh one
        if c["window"] and not c["running"]:
            self._auto_confirm = None  # this run already exited
            return
        if c["running"] and c["phase"] == "await_confirm":
            self._auto_confirm = None

            def done(_, error):
                if error:
                    self.show_error("Could not answer the deploy prompt: %s\nClick Confirm deploy instead." % error)
                else:
                    self.notify("deploy.sh prompt answered (Y)")
                self.poll_status()

            self.submit(g1ctl.confirm_deploy, done)

    def on_confirm_deploy(self):
        text = (
            "Start the deployment on the real robot?\n\nThe robot will immediately move to its default pose "
            "(about 3 s); the grippers close, then open.\n\n" + safety_checklist(self.mode) + "\n\n"
            "Check the deployment configuration under Logs > Controller."
        )
        if not self._ask("Confirm deploy", text):
            return
        self._auto_confirm = None
        self.submit(g1ctl.confirm_deploy, lambda _, e: (self.show_error(str(e)) if e else None, self.poll_status()))

    def on_stop_controller(self):
        c = self.comp("controller")
        if c["running"] and not self._ask(
            "Stop controller",
            "Stopping sends O (e-stop): the controller sends a damping command and exits. The robot goes limp "
            "and falls unless supported.\n\nStop the controller?",
        ):
            return
        self._auto_confirm = None
        self.stop("controller")

    def on_start_recorder(self):
        self._read_settings_widgets()
        s = self.status
        rec = self.settings["recorder"]
        notes = []
        if not rec["task_prompt"]:
            self.show_error("Enter the task prompt first; it is written into the dataset and used at deployment.")
            return
        if int(rec["frequency"]) != 30:
            notes.append(
                "• The sample rate is %s Hz, but the Psi-0 conversion needs 30 Hz (Settings > Recording)."
                % rec["frequency"]
            )
        if not self.comp("controller")["running"]:
            notes.append("• The controller is not running: the recorder will wait for controller data.")
        if not s["camera"]["reachable"]:
            notes.append("• The camera on PC2 is not streaming.")
        if self.settings["controller"]["hand_type"] == "dex1" and not self._dex1_ok():
            notes.append("• No Dex1 gripper state (check the gripper service on PC2). Gripper data would be 0.")
        if notes and not self._ask("Start recording", "\n".join(notes) + "\n\nStart anyway?"):
            return
        self.start("recorder", then=lambda _: self._show_log("recorder"))

    def on_stop_recorder(self):
        c = self.comp("recorder")
        if c["phase"] in ("recording", "saving") and not self._ask(
            "Stop recording",
            "An episode is being recorded or saved; stopping now loses it.\n\n"
            "Click Stop and save episode first and wait for the save to finish.\n\nStop anyway?",
        ):
            return
        self.stop("recorder")

    def episode(self, action):
        self.submit(
            lambda: g1ctl.episode(action), lambda _, e: (self.show_error(str(e)) if e else None, self.poll_status())
        )

    def on_stand_up(self):
        self._read_settings_widgets()
        instruction = self.settings["client"]["instruction"]
        if not instruction:
            self.show_error("Enter the task instruction in the Policy row first (the text the model was trained with).")
            return
        notes = []
        if not self.status["camera"]["reachable"]:
            notes.append("• The camera on PC2 is not streaming; the policy client cannot observe.")
        if self.settings["controller"]["hand_type"] == "dex1" and not self._dex1_ok():
            notes.append("• No Dex1 gripper state: the grippers will not move and the policy sees gripper state 0.")
        text = (
            "The controller starts control: the robot leaves its default pose and the SONIC planner keeps it "
            "standing in place. The Psi-0 policy does not run yet (that is ▶ Start policy).\n\n"
            "Lower the robot until its feet are flat, but keep the gantry slightly taut.\n\n"
            "This also starts the policy client with the instruction «%s».\n\n" % instruction
        ) + safety_checklist(DEPLOY)
        if notes:
            text += "\n\nNote:\n" + "\n".join(notes)
        if not self._ask("Stand up", text):
            return
        cfg = self._cfg()
        self.ctrl_stand.setEnabled(False)

        def done(result, error):
            if error:
                self.show_error("Could not stand up:\n%s" % error)
            else:
                self.notify("Standing: %s" % result.get("note", "the planner holds the robot"))
            self.poll_status()

        self.notify("Standing up (starting the policy client first)…")
        self._show_log("policy_client")
        self.submit(lambda: g1ctl.stand(cfg), done)

    def on_start_policy(self):
        c = self.comp("policy_client")
        resuming = c["phase"] == "holding"
        text = (
            "Instruction: «%s» (set when the client started; to change it, stop the policy and stand up again)\n\n"
            "From the next action, the robot follows the Psi-0 policy.\n\n"
            "• Hold (F9): the planner keeps the robot standing; policy actions are ignored.\n"
            "• Stop policy: the client sends stop; the robot goes limp and the controller exits.\n"
            "• E-STOP (F12): the same, fastest path.\n\n" % self.settings["client"]["instruction"]
        ) + safety_checklist(DEPLOY)
        if not self._ask("Resume policy" if resuming else "Start policy", text):
            return
        self._client_cmd("go")

    def _client_cmd(self, action):
        def done(_, error):
            if error:
                self.show_error("Could not send %s: %s" % (action, error))
            else:
                self.notify("Sent %s to the policy client" % action)
            self.poll_status()

        self.submit(lambda: g1ctl.client_command(action), done)

    def on_hold(self):
        if self.comp("policy_client")["running"]:
            self._client_cmd("hold")

    def on_stop_policy(self):
        c = self.comp("policy_client")
        if c["running"] and c["phase"] not in ("starting", "standby") and not self._ask(
            "Stop policy",
            "Stopping the client sends stop to the controller: it sends a damping command and exits. The robot "
            "goes limp and falls unless supported.\n\nTo pause and keep the robot standing, use Hold instead.\n\n"
            "Stop the policy?",
        ):
            return
        self.stop("policy_client")

    def on_stop_all(self):
        if not self._ask(
            "Stop all",
            "Stops everything on this PC, in order: controller (sends O; the robot goes limp), policy client, "
            "recording, PICO stream, policy server, PICO service, Dex1 monitor.\n\nThe gripper service and the "
            "camera server on PC2 keep running.\n\nSave any episode being recorded first, and make sure the robot "
            "is supported.\n\nStop everything?",
        ):
            return
        self._auto_confirm = None

        def work():
            return {n: g1ctl.stop_component(n) for n in g1ctl.STOP_ORDER}

        def done(result, error):
            if error:
                self.show_error(str(error))
            else:
                problems = ["%s: %s" % (k, v.get("note")) for k, v in result.items() if not v.get("stopped", True)]
                if problems:
                    self.show_error("\n".join(problems))
                else:
                    self.notify("Everything stopped")
            self.poll_status()

        self.notify("Stopping everything…")
        self.submit(work, done)

    def on_net_up(self):
        self._read_settings_widgets()
        iface = (self.status or {}).get("net", {}).get("iface") or ""
        cidr = self.settings["robot"]["local_cidr"]
        if not iface:
            self.show_error("No robot network interface found; set it under Settings > Robot network.")
            return
        if not self._ask(
            "Configure interface",
            "Runs on this PC:\n\nsudo ip link set %s up\nsudo ip addr replace %s dev %s\n\n"
            "NetworkManager may remove this address again; to keep it, give the interface a static address "
            "(see console/README.md)." % (iface, cidr, iface),
            QMessageBox.Question,
        ):
            return

        def work():
            r = g1ctl.net_up(iface, cidr)
            if r.get("error") != "sudo_password_required":
                return r
            return {"need_password": True}

        def done(result, error):
            if error:
                self.show_error("Could not configure the interface: %s" % error)
            elif result.get("need_password"):
                pw, ok = QInputDialog.getText(
                    self, "sudo password required", "sudo password on this PC:", QLineEdit.Password
                )
                if ok and pw:
                    self.submit(lambda: self._net_up_sudo(iface, cidr, pw), done)
            else:
                self.notify("Interface configured")
            self.poll_status()

        self.submit(work, done)

    @staticmethod
    def _net_up_sudo(iface, cidr, password):
        r = subprocess.run(
            ["sudo", "-S", "-p", "", sys.executable, g1ctl.CTL_PATH, "net-up", iface, cidr],
            input=password + "\n",
            capture_output=True,
            text=True,
            timeout=20,
        )
        lines = r.stdout.strip().splitlines()
        try:
            result = json.loads(lines[-1]) if lines else None
        except ValueError:
            result = None
        if not isinstance(result, dict):
            raise CtlError((r.stderr or r.stdout).strip()[-400:] or "sudo exited with %d" % r.returncode)
        if not result.get("ok", True):
            raise CtlError(result.get("error", "failed"))
        return result

    def on_save_settings(self):
        self.save_settings()
        self.notify("Settings saved to %s" % g1ctl.SETTINGS_PATH)
        self.poll_status()

    # ------------------------------------------------------------------
    # PC2: Dex1 gripper service and camera server
    # ------------------------------------------------------------------
    def _pc2_cfg(self, ask, read_form=True):
        """PC2 settings with a usable password, or None (asks once per session if allowed)."""
        if read_form:
            self._read_settings_widgets()
        cfg = copy.deepcopy(self.settings["pc2"])
        if not cfg.get("password"):
            cfg["password"] = self._pc2_password
        needs_password = cfg.get("use_sudo", True) or not cfg.get("key_file")
        if needs_password and not cfg["password"]:
            if not ask:
                return None
            pw, ok = QInputDialog.getText(
                self,
                "PC2 password",
                "Password for %s@%s (also used for sudo):" % (cfg["user"], cfg["host"]),
                QLineEdit.Password,
            )
            if not ok or not pw:
                return None
            self._pc2_password = cfg["password"] = pw
        return cfg

    def poll_pc2(self):
        s = self.status
        if self._pc2_busy or not s:
            return
        if not s["net"]["carrier"]:  # PC2 is unreachable; don't wait for SSH timeouts
            self.pc2_state = None
            return
        cfg = self._pc2_cfg(ask=False, read_form=False)
        if cfg is None:
            return
        self._pc2_busy = True

        def done(result, error):
            self._pc2_busy = False
            self.pc2_state = {"error": str(error)} if error else result
            self.update_ui()

        self.submit(lambda: self.pc2.status(cfg), done)

    def _pc2_action(self, label, fn, on_ok):
        cfg = self._pc2_cfg(ask=True)
        if cfg is None:
            return
        self._pc2_busy = True
        self.update_ui()

        def done(result, error):
            self._pc2_busy = False
            if error:
                self.show_error("Could not %s: %s" % (label, error))
            else:
                on_ok(result)
            self.update_ui()
            QTimer.singleShot(200, self.poll_pc2)

        self.notify("%s%s on PC2…" % (label[0].upper(), label[1:]))
        self.submit(lambda: fn(cfg), done)

    def on_dex1_service_start(self):
        def ok(result):
            self.notify("Dex1 gripper service " + ("started" if result["started"] else "was already running"))
            if not self.comp("dex1_monitor")["running"]:
                self.start("dex1_monitor")  # confirm that gripper state reaches this PC

        self._pc2_action("start the Dex1 gripper service", self.pc2.dex1_start, ok)

    def on_dex1_service_stop(self):
        if not self._ask(
            "Stop Dex1 service",
            "Stop dex1_1_gripper_server on PC2? The grippers stop responding until it is started again.",
        ):
            return

        def ok(result):
            if not result["stopped"]:
                self.show_error(result["note"])
            else:
                self.notify("Dex1 gripper service stopped")

        self._pc2_action("stop the Dex1 gripper service", self.pc2.dex1_stop, ok)

    def on_camera_start(self):
        camera = copy.deepcopy(self.settings["camera"])

        def ok(result):
            self.notify("Camera server " + ("started on PC2" if result["started"] else "was already running"))

        self._pc2_action("start the camera server", lambda cfg: self.pc2.camera_start(cfg, camera), ok)

    def on_camera_stop(self):
        recording = self.comp("recorder")["phase"] in ("recording", "saving")
        policy = self.comp("policy_client")["running"]
        if (recording or policy) and not self._ask(
            "Stop camera",
            "The %s uses the camera. Stop the camera server anyway?" % ("recorder" if recording else "policy client"),
        ):
            return

        def ok(result):
            if not result["stopped"]:
                self.show_error(result["note"])
            else:
                self.notify("Camera server stopped")

        self._pc2_action("stop the camera server", self.pc2.camera_stop, ok)

    # ------------------------------------------------------------------
    # Setup check
    # ------------------------------------------------------------------
    def on_check_setup(self):
        cfg = self._cfg()
        pc2_cfg = self._pc2_cfg(ask=False, read_form=False)
        carrier = bool(self.status and self.status["net"]["carrier"])

        def work():
            checks = g1ctl.setup_check(cfg)["checks"]
            group = "PC2 (%s)" % cfg["pc2"]["host"]
            if not carrier:
                checks.append({"group": group, "item": "reachable", "ok": False, "detail": "robot interface has no link"})
            elif pc2_cfg is None:
                checks.append({"group": group, "item": "checked", "ok": False, "detail": "no PC2 password yet; click a PC2 Start button once"})
            else:
                p = cfg["pc2"]
                repo = p["camera_repo"].replace("~", "$HOME", 1) if p["camera_repo"].startswith("~") else p["camera_repo"]
                dex1 = p["dex1_dir"].replace("~", "$HOME", 1) if p["dex1_dir"].startswith("~") else p["dex1_dir"]
                # The Python module each camera type's driver needs on PC2: (module, label, how to install it)
                sdk = {
                    "realsense": ("pyrealsense2", "RealSense driver (pyrealsense2)",
                                  "on PC2: cd %s && uv pip install --python %s pyrealsense2" % (p["camera_repo"], p["camera_python"])),
                    "zed": ("pyzed.sl", "ZED SDK (pyzed)", "install the ZED SDK and its Python API on PC2"),
                    "oak": ("depthai", "OAK driver (depthai)", "run install_scripts/install_camera_server.sh on PC2"),
                    "oak_mono": ("depthai", "OAK driver (depthai)", "run install_scripts/install_camera_server.sh on PC2"),
                }.get(cfg["camera"]["type"])
                cmd = 'test -d "%s" && echo DEX1; cd "%s" 2>/dev/null && test -x %s && echo PY' % (dex1, repo, p["camera_python"])
                if sdk:
                    cmd += " && %s -c 'import %s' 2>/dev/null && echo SDK" % (p["camera_python"], sdk[0])
                cmd += "; true"
                try:
                    _, out, _ = self.pc2.run(pc2_cfg, cmd, timeout=30)
                    checks.append({"group": group, "item": "SSH login", "ok": True, "detail": ""})
                    checks.append({"group": group, "item": "Gripper service directory %s" % p["dex1_dir"], "ok": "DEX1" in out, "detail": ""})
                    checks.append(
                        {
                            "group": group,
                            "item": "Camera Python %s/%s" % (p["camera_repo"], p["camera_python"]),
                            "ok": "PY" in out,
                            "detail": "" if "PY" in out else "set up the camera server on PC2 (INSTALL.md 2.2)",
                        }
                    )
                    if sdk:
                        checks.append(
                            {
                                "group": group,
                                "item": "%s in the camera Python" % sdk[1],
                                "ok": "SDK" in out,
                                "detail": "" if "SDK" in out else sdk[2],
                            }
                        )
                except Exception as e:
                    checks.append({"group": group, "item": "SSH login", "ok": False, "detail": str(e)})
            return checks

        def done(checks, error):
            if error:
                self.show_error(str(error))
                return
            lines, group = [], None
            for c in checks:
                if c["group"] != group:
                    group = c["group"]
                    lines.append("<p><b>%s</b></p>" % group)
                mark = "<span style='color:%s'>%s</span>" % (COLORS["ok"], "✔") if c["ok"] else (
                    "<span style='color:%s'>%s</span>" % (COLORS["error"], "✘")
                )
                detail = (" — <code>%s</code>" % c["detail"]) if c["detail"] else ""
                lines.append("%s %s%s<br>" % (mark, c["item"], detail))
            missing = sum(1 for c in checks if not c["ok"])
            box = QMessageBox(self)
            box.setWindowTitle("Setup check")
            box.setIcon(QMessageBox.Information if not missing else QMessageBox.Warning)
            box.setTextFormat(Qt.RichText)
            box.setText(("All set." if not missing else "%d item(s) need attention." % missing) + "".join(lines))
            box.exec()

        self.notify("Checking the setup…")
        self.submit(work, done)

    # ------------------------------------------------------------------
    # Emergency stop
    # ------------------------------------------------------------------
    def on_estop(self):
        self._auto_confirm = None
        self.estop_btn.setText("Sending E-STOP…")

        def worker():
            try:
                t0 = time.time()
                try:
                    g1ctl.fast_estop()
                    fast_error = None
                except Exception as e:
                    fast_error = e
                sent_ms = (time.time() - t0) * 1000
                # Confirm from the log (this also stops the policy client); resend if the fast path failed.
                result = g1ctl.estop(send=fast_error is not None, wait=2.0)
                result["sent_ms"] = sent_ms
                result["total_ms"] = (time.time() - t0) * 1000
                error = None
            except Exception as e:
                result, error = None, e
            self.bridge.done.emit(self._on_estop_done, result, error)

        threading.Thread(target=worker, daemon=True).start()

    def _on_estop_done(self, result, error):
        self.estop_btn.setText("E-STOP (O)\nF12")
        if error:
            QMessageBox.critical(
                self, "E-stop failed", "Could not send the e-stop: %s\n\nUse the hardware e-stop now!" % error
            )
        elif result.get("note") == "controller is not running":
            self.notify(
                "The controller is not running; nothing to stop"
                + ("; policy client stopped" if result.get("client_stopped") else "")
            )
        elif result.get("confirmed"):
            self.notify("E-stop confirmed: sent in %.0f ms, confirmed in %.0f ms" % (result["sent_ms"], result["total_ms"]))
        else:
            QMessageBox.critical(
                self,
                "E-stop not confirmed",
                "O was sent, but the controller log did not show the e-stop within 2 s.\n\nUse the hardware e-stop now!",
            )
        self.poll_status()

    # ------------------------------------------------------------------
    # Logs
    # ------------------------------------------------------------------
    def _show_log(self, name, switch_tab=True):
        idx = self.log_combo.findData(name)
        if idx >= 0:
            self.log_combo.setCurrentIndex(idx)
        if switch_tab:
            self.tabs.setCurrentIndex(0)

    def poll_logs(self, force=False):
        if self._logs_busy or self.tabs.currentIndex() != 0:
            return
        if not force and not self.log_follow.isChecked():
            return
        name = self.log_combo.currentData()
        quiet = self.log_quiet.isChecked()
        if name == "pc2_camera":
            cfg = self._pc2_cfg(ask=False, read_form=False)
            if cfg is None or not (self.status and self.status["net"]["carrier"]):
                self.log_path_label.setText("PC2 not reachable yet (no link or no PC2 password)")
                return
            fn = lambda: dict(self.pc2.camera_logs(cfg, 400), name=name)  # noqa: E731
        else:
            fn = lambda: g1ctl.logs(name, 400, quiet)  # noqa: E731
        self._logs_busy = True

        def done(result, error):
            self._logs_busy = False
            if error or result.get("name") != self.log_combo.currentData():
                return
            self.log_path_label.setText(result.get("path") or "(no log yet)")
            text = "\n".join(result["lines"])
            if text == self.log_view.toPlainText():
                return
            bar = self.log_view.verticalScrollBar()
            at_bottom = bar.value() >= bar.maximum() - 4
            old = bar.value()
            self.log_view.setPlainText(text)
            bar.setValue(bar.maximum() if at_bottom else old)

        self.submit(fn, done)

    # ------------------------------------------------------------------
    # Camera preview (a local process subscribes to the PC2 camera server)
    # ------------------------------------------------------------------
    def toggle_preview(self):
        if self._preview_proc:
            self.stop_preview()
            return
        try:
            argv = g1ctl.preview_command(copy.deepcopy(self.settings), 8)
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        except Exception as e:
            self.show_error("Could not open the preview: %s" % e)
            return
        self._preview_proc = proc
        self._preview_stop.clear()
        self._frames, self._frames_t0 = 0, time.time()
        self.preview_btn.setText("Stop preview")
        threading.Thread(target=self._preview_loop, args=(proc,), daemon=True).start()

    def _preview_loop(self, proc):
        reason = ""
        try:
            while not self._preview_stop.is_set():
                data, swap = read_frame(proc.stdout)
                self.bridge.frame.emit(data, swap)
        except Exception as e:
            reason = "" if self._preview_stop.is_set() else str(e)
        self.bridge.preview_ended.emit(reason)

    def stop_preview(self):
        self._preview_stop.set()
        if self._preview_proc:
            try:
                self._preview_proc.kill()
                self._preview_proc.wait(timeout=2)
            except Exception:
                pass
        self._preview_proc = None
        self.preview_btn.setText("Start preview")

    def _on_preview_ended(self, reason):
        if self._preview_proc:
            self.stop_preview()
        if reason:
            self.preview_label.setText("Preview stopped: %s" % reason)

    def _on_frame(self, data, swap):
        if not data:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("No image (is the camera server on PC2 running?)")
            return
        image = QImage.fromData(data, "JPG")
        if image.isNull():
            return
        if swap:  # the camera server JPEG-encodes RGB arrays as if they were BGR
            image = image.rgbSwapped()
        self._frames += 1
        elapsed = time.time() - self._frames_t0
        if elapsed > 2:
            self.preview_info.setText("%d×%d · %.1f fps" % (image.width(), image.height(), self._frames / elapsed))
            self._frames, self._frames_t0 = 0, time.time()
        self.preview_label.setPixmap(
            QPixmap.fromImage(image).scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    # ------------------------------------------------------------------
    # Recordings
    # ------------------------------------------------------------------
    def refresh_sessions(self):
        cfg = self._cfg()

        def done(result, error):
            if error:
                self.show_error(str(error))
                return
            self.data_root.setText("Data directory: %s" % result["root"])
            self._sessions = result["sessions"]
            self.sessions_table.setRowCount(len(self._sessions))
            for i, sess in enumerate(self._sessions):
                fps = sess.get("fps")
                values = [
                    sess["name"],
                    str(sess["episodes"]),
                    str(sess["discarded"]),
                    str(sess["frames"]),
                    "?" if fps is None else ("%g" % fps),
                    fmt_bytes(sess.get("bytes")),
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(sess["mtime"])),
                ]
                for j, v in enumerate(values):
                    item = QTableWidgetItem(v)
                    if j == 4 and fps is not None and round(float(fps)) != 30:
                        item.setForeground(QBrush(QColor(COLORS["error"])))
                        item.setToolTip("The Psi-0 conversion needs 30 fps recordings")
                    self.sessions_table.setItem(i, j, item)

        self.submit(lambda: g1ctl.sessions(cfg), done)

    def _selected_sessions(self):
        rows = sorted({i.row() for i in self.sessions_table.selectedIndexes()})
        if not rows:
            self.show_error("Select a session in the table first (click Refresh if it is empty)")
        return [self._sessions[r] for r in rows]

    def open_session_folder(self):
        sel = self._selected_sessions()
        if sel:
            QDesktopServices.openUrl(QUrl.fromLocalFile(sel[0]["path"]))

    def copy_convert_cmd(self):
        sel = self._selected_sessions()
        if not sel:
            return
        sess = sel[0]
        psi = g1ctl.resolve_paths(self.settings)["psi"]
        task = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sess["name"])
        cmd = (
            "cd %s && source .venv-psi/bin/activate && set -a && source .env && set +a && \\\n"
            "python scripts/data/raw_sonic_to_psi_lerobot.py --data-root=%s \\\n"
            "    --work-dir=data/sonic/lerobot --repo-id=%s --robot-type=g1 && \\\n"
            "python scripts/data/calc_modality_stats.py --task-dir=data/sonic/lerobot/%s"
        ) % (psi, sess["path"], task, task)
        QApplication.clipboard().setText(cmd)
        self.notify("Copied the conversion command for %s (dataset name: %s)" % (sess["name"], task))

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        running = [n for n in ("controller", "policy_client", "recorder") if self.status and self.comp(n)["running"]]
        if running and not self._ask(
            "Close console",
            "%s still running (tmux session g1). They keep running after this window closes; reopen the console "
            "to control them. Until then, stop the robot with the hardware e-stop or "
            "`python3 console/g1ctl.py estop`.\n\nClose anyway?" % ", ".join(running),
        ):
            event.ignore()
            return
        self.save_settings()
        self.stop_preview()
        self.pc2.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("G1 Console")
    app.setWindowIcon(QIcon(os.path.join(os.path.dirname(os.path.abspath(__file__)), "g1_console.svg")))
    window = Console()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
