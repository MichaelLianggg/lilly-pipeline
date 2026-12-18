#!/usr/bin/env python3
"""Process manager for the G1 console: teleop, recording and Psi-0 deployment on one Linux PC.

Every component runs in its own window of the tmux session ``g1`` on this PC, so the
robot stack keeps running if the console window closes. The console (g1_console.py)
imports this module; it also works by hand:

    python3 console/g1ctl.py check            # what is missing on this PC
    python3 console/g1ctl.py status
    python3 console/g1ctl.py start controller
    python3 console/g1ctl.py estop
    tmux attach -t g1                         # watch or type into any component window

The robot's PC2 (Dex1 gripper service, camera server) is handled by pc2.py over SSH.

Uses only the Python standard library. Every command prints one JSON object.
Settings come from ~/.g1_console/settings.json (written by the console) merged over DEFAULTS.
"""

import argparse
import base64
import copy
import json
import os
import platform
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import time

SESSION = "g1"
STATE_DIR = os.path.expanduser("~/.g1_console")
RUN_DIR = os.path.join(STATE_DIR, "run")
LOG_DIR = os.path.join(STATE_DIR, "logs")
SETTINGS_PATH = os.path.join(STATE_DIR, "settings.json")
DEX1_STATE_FILE = os.path.join(RUN_DIR, "dex1_state.json")
PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTL_PATH = os.path.abspath(__file__)

PICO_SERVICE_DIR = "/opt/apps/roboticsservice"
PICO_SERVICE_PORT = 63901
KEYBOARD_PORT = 5580
TOKEN_PORT = 5556  # PICO streamer / policy client -> controller (zmq_manager)
STATE_PORT = 5557  # controller -> recorder / policy client (robot state)
DEFAULT_PLANNER = "planner/target_vel/V2/planner_sonic.onnx"  # deploy.sh's default

COMPONENTS = [
    "pico_service",
    "streamer",
    "controller",
    "dex1_monitor",
    "recorder",
    "keys",
    "policy_server",
    "policy_client",
]
TELEOP_ONLY = ["pico_service", "streamer", "recorder", "keys"]
DEPLOY_ONLY = ["policy_server", "policy_client"]
# Controller first: 'O' damps the robot at once; then nothing is left to drive it.
STOP_ORDER = [
    "controller",
    "policy_client",
    "recorder",
    "keys",
    "streamer",
    "policy_server",
    "pico_service",
    "dex1_monitor",
]

DEFAULTS = {
    # Empty paths mean "inside this repository" (see resolve_paths).
    "paths": {
        "sonic_repo": "",
        "psi_repo": "",
        "psi_python": "",
        "client_dir": "",
        "client_python": "",
        "tensorrt_root": "~/TensorRT",
    },
    "robot": {
        "iface": "",  # empty = auto-detect the wired interface to the robot
        "local_cidr": "192.168.123.222/24",
        "robot_ip": "192.168.123.161",
    },
    "pico": {"display": ""},  # empty: run PC Service headless (Qt offscreen)
    # Must be the same for recording and deployment: the policy predicts this SONIC model's motion tokens.
    "controller": {
        "model": "policy/sonic_v1_1/model",
        "obs_config": "policy/sonic_v1_1/observation_config.yaml",
        "planner": "",
        "motion_data": "",
        "hand_type": "dex1",
        "kp_scale": "4,10=1.5",
        "kd_scale": "4,10=1.5",
        "auto_confirm": True,
    },
    # The camera server runs on PC2 (see pc2.py); this PC subscribes to it over the robot network.
    "camera": {"type": "realsense", "device_id": "", "fps": 30, "port": 5555},
    "recorder": {
        "task_prompt": "pick up the cup",
        "output_dir": "~/sonic_recordings",
        "dataset_name": "",
        "frequency": 30,  # must match FPS in Psi0/scripts/data/raw_sonic_to_psi_lerobot.py
        "tts": True,
    },
    "psi": {
        "server_script": "src/psi/deploy/serve_psi0_sonic.py",
        "run_dir": "",
        "ckpt_step": 40000,
        "host": "127.0.0.1",
        "port": 8014,
        "action_exec_horizon": 30,
        "gpu": "0",
        "trt_engine": "",  # TensorRT action-head engine (python -m psi.deploy.trt_action_head); empty = PyTorch
    },
    "client": {"instruction": "", "state_history": 1},
    # The robot's PC2: Dex1 gripper service and camera server. Reached directly over the robot network.
    "pc2": {
        "host": "192.168.123.164",
        "port": 22,
        "user": "unitree",
        "password": "",  # empty = asked once per console session
        "key_file": "",
        "use_sudo": True,
        "dex1_dir": "~/dex1_1_service/bin",
        "dex1_command": "./dex1_1_gripper_server --network eth0",
        "camera_repo": "~/GR00T-WholeBodyControl",
        "camera_python": ".venv_camera/bin/python",
    },
    "ui": {"mode": "teleop"},
}


class CtlError(Exception):
    pass


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config():
    try:
        with open(SETTINGS_PATH) as f:
            return merge(DEFAULTS, json.load(f))
    except (OSError, ValueError):
        return copy.deepcopy(DEFAULTS)


def save_config(cfg):
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    os.chmod(tmp, 0o600)  # may hold the PC2 password
    os.replace(tmp, SETTINGS_PATH)


def xpath(path, base=None):
    """Expand ~ and make a path absolute (relative to base when given)."""
    path = os.path.expanduser(str(path))
    if base and not os.path.isabs(path):
        path = os.path.join(os.path.expanduser(base), path)
    return path


def resolve_paths(cfg):
    p = cfg["paths"]
    sonic = xpath(p.get("sonic_repo") or os.path.join(PIPELINE_ROOT, "GR00T-WholeBodyControl"))
    psi = xpath(p.get("psi_repo") or os.path.join(PIPELINE_ROOT, "Psi0"))
    return {
        "sonic": sonic,
        "deploy": os.path.join(sonic, "gear_sonic_deploy"),
        "psi": psi,
        "psi_python": xpath(p.get("psi_python") or os.path.join(psi, ".venv-psi", "bin", "python")),
        "client_dir": xpath(p.get("client_dir") or os.path.join(psi, "third_party", "GR00T-WholeBodyControl")),
        "client_python": xpath(p.get("client_python") or os.path.join(sonic, ".venv_teleop", "bin", "python")),
        "tensorrt": xpath(p.get("tensorrt_root") or "~/TensorRT"),
    }


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def run(cmd, check=False, timeout=10):
    return subprocess.run(cmd, capture_output=True, text=True, check=check, timeout=timeout)


def tmux(*args, check=True):
    r = run(["tmux", *args])
    if check and r.returncode != 0:
        raise CtlError("tmux %s failed: %s" % (args[0], r.stderr.strip()))
    return r


def target(name):
    return "=%s:=%s" % (SESSION, name)


def read_text(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def tail_bytes(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read()
    except OSError:
        return b""


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*(\x07|\x1b\\)|\x1b[()][A-Z0-9]|\x1b[=>]")


def clean_lines(raw):
    text = ANSI_RE.sub("", raw.decode("utf-8", errors="replace"))
    lines = []
    for line in text.split("\n"):
        # Keep what a terminal would show after carriage-return overwrites.
        parts = line.rstrip("\r").split("\r")
        lines.append(parts[-1])
    return lines


def log_path(name):
    return os.path.join(LOG_DIR, name + ".log")


def exit_file(name):
    return os.path.join(RUN_DIR, name + ".exit")


def is_lfs_pointer(path):
    """True for a Git LFS pointer file left where the real binary should be."""
    try:
        with open(path, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def venv_python(repo, venv, installer):
    path = os.path.join(repo, venv, "bin", "python")
    if not os.path.exists(path):
        raise CtlError("%s is missing. Create it once: cd %s && bash %s" % (path, repo, installer))
    return path


# --------------------------------------------------------------------------
# tmux session / windows
# --------------------------------------------------------------------------
def session_exists():
    if not shutil.which("tmux"):
        return False
    return tmux("has-session", "-t", "=" + SESSION, check=False).returncode == 0


def ensure_session(cwd):
    if not shutil.which("tmux"):
        raise CtlError("tmux is not installed: sudo apt install tmux")
    os.makedirs(RUN_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    if not session_exists():
        tmux("new-session", "-d", "-s", SESSION, "-n", "shell", "-x", "220", "-y", "50", "-c", cwd)
        tmux("set-option", "-t", "=%s:" % SESSION, "history-limit", "20000")


def list_windows():
    if not session_exists():
        return {}
    r = tmux("list-panes", "-s", "-t", "=" + SESSION, "-F", "#{window_name}\t#{pane_pid}\t#{pane_dead}", check=False)
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            out[parts[0]] = {"pane_pid": int(parts[1] or 0), "dead": parts[2] == "1"}
    return out


def is_running(name, windows=None):
    windows = list_windows() if windows is None else windows
    win = windows.get(name)
    return bool(win) and not win["dead"] and not os.path.exists(exit_file(name))


def child_pids(pid):
    r = run(["pgrep", "-P", str(pid)])
    pids = [int(p) for p in r.stdout.split()]
    for p in list(pids):
        pids += child_pids(p)
    return pids


def launch(name, cwd, argv, env=None, unset=()):
    """Run argv in a new tmux window; output is logged and the exit code recorded."""
    ensure_session(cwd)
    windows = list_windows()
    if is_running(name, windows):
        raise CtlError("%s is already running" % name)
    if name in windows:
        tmux("kill-window", "-t", target(name), check=False)

    go_file = os.path.join(RUN_DIR, name + ".go")
    script_path = os.path.join(RUN_DIR, name + ".sh")
    cmd = " ".join(shlex.quote(a) for a in argv)
    q = shlex.quote
    lines = [
        "#!/usr/bin/env bash",
        "trap 'true' INT  # Ctrl+C stops the component, not this wrapper",
        "while [ ! -e %s ]; do sleep 0.05; done; rm -f %s" % (q(go_file), q(go_file)),
        'finish() { echo "$1" > %s; echo; echo "[g1ctl] $(date \'+%%F %%T\') %s exited with code $1"; exec sleep infinity; }'
        % (q(exit_file(name)), name),
        "cd %s || finish 1" % q(cwd),
    ]
    lines += ["unset %s" % var for var in unset]
    lines += ["export %s=%s" % (k, q(str(v))) for k, v in (env or {}).items()]
    lines += [
        "echo \"[g1ctl] $(date '+%%F %%T') start %s\"" % name,
        "echo %s" % q("[g1ctl] $ " + cmd),
        cmd,
        "finish $?",
    ]
    with open(script_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    for stale in (exit_file(name), go_file):
        if os.path.exists(stale):
            os.remove(stale)
    real_log = os.path.join(LOG_DIR, "%s-%s.log" % (name, time.strftime("%Y%m%d-%H%M%S")))
    link = log_path(name)
    tmp_link = link + ".tmp"
    if os.path.lexists(tmp_link):
        os.remove(tmp_link)
    os.symlink(os.path.basename(real_log), tmp_link)
    os.replace(tmp_link, link)

    tmux("new-window", "-d", "-t", "=" + SESSION + ":", "-n", name, "-c", cwd, "bash " + q(script_path))
    tmux("pipe-pane", "-t", target(name), "-o", "cat >> " + q(real_log), check=False)
    open(go_file, "w").close()
    return {"log": real_log}


def wait_exit(name, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not is_running(name):
            return True
        time.sleep(0.2)
    return not is_running(name)


def stop_component(name, force=True):
    windows = list_windows()
    if name not in windows:
        return {"stopped": True, "note": "not running"}
    if is_running(name, windows):
        if name == "controller":
            # 'O' is the controller's emergency stop: damping command, then exit.
            tmux("send-keys", "-t", target(name), "O", check=False)
            if not wait_exit(name, 15):
                return {"stopped": False, "note": "controller did not exit after O; check its window"}
        else:
            # A second Ctrl+C ends Python processes whose worker threads keep them alive.
            tmux("send-keys", "-t", target(name), "C-c", check=False)
            if not wait_exit(name, 4):
                tmux("send-keys", "-t", target(name), "C-c", check=False)
            if not wait_exit(name, 6):
                if not force:
                    return {"stopped": False, "note": "%s did not exit after Ctrl+C" % name}
                pids = child_pids(windows[name]["pane_pid"])
                tmux("kill-window", "-t", target(name), check=False)
                time.sleep(1.0)
                for pid in pids:
                    try:
                        os.kill(pid, 9)
                    except OSError:
                        pass
                return {"stopped": True, "note": "%s killed after Ctrl+C timeout" % name}
    tmux("kill-window", "-t", target(name), check=False)
    return {"stopped": True}


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
def listening_ports():
    r = run(["ss", "-Hltn"])
    ports = set()
    for line in r.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 4:
            port = fields[3].rsplit(":", 1)[-1]
            if port.isdigit():
                ports.add(int(port))
    return ports


def pico_peers():
    r = run(["ss", "-Htn", "state", "established", "( sport = :%d )" % PICO_SERVICE_PORT])
    peers = []
    for line in r.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 4:
            peers.append(fields[3].rsplit(":", 1)[0].replace("[::ffff:", "").strip("[]"))
    return sorted(set(peers))


def ipv4_addresses():
    r = run(["ip", "-4", "-o", "addr", "show"])
    out = []
    for line in r.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 4:
            iface, cidr = fields[1], fields[3]
            if iface == "lo" or iface.startswith(("docker", "br-", "veth", "virbr", "tailscale")):
                continue
            out.append({"iface": iface, "cidr": cidr})
    return out


def default_route_iface():
    m = re.search(r"\bdev (\S+)", run(["ip", "-4", "route", "show", "default"]).stdout)
    return m.group(1) if m else ""


def has_carrier(iface):
    return read_text("/sys/class/net/%s/carrier" % iface, "0") == "1"


def robot_iface(cfg, addrs=None):
    """The interface to the robot: the setting, else the wired one on 192.168.123.x / with a link."""
    iface = (cfg["robot"].get("iface") or "").strip()
    if iface:
        return iface
    for a in addrs if addrs is not None else ipv4_addresses():
        if a["cidr"].startswith("192.168.123."):
            return a["iface"]
    default = default_route_iface()
    try:
        names = sorted(os.listdir("/sys/class/net"))
    except OSError:
        names = []
    wired = [n for n in names if n.startswith(("en", "eth")) and n != default]
    linked = [n for n in wired if has_carrier(n)]
    return (linked or wired or [""])[0]


def net_status(cfg, addrs):
    iface = robot_iface(cfg, addrs)
    base = "/sys/class/net/" + iface
    exists = bool(iface) and os.path.isdir(base)
    carrier = has_carrier(iface) if exists else False
    info = {
        "iface": iface,
        "auto": not (cfg["robot"].get("iface") or "").strip(),
        "exists": exists,
        "carrier": carrier,
        "ipv4": [a["cidr"] for a in addrs if a["iface"] == iface],
        "robot_ip": cfg["robot"]["robot_ip"],
        "robot_ping": None,
    }
    if carrier and cfg["robot"].get("robot_ip"):
        info["robot_ping"] = run(["ping", "-c", "1", "-W", "0.5", "-q", cfg["robot"]["robot_ip"]]).returncode == 0
    return info


def tcp_open(host, port, timeout=0.3):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


# --------------------------------------------------------------------------
# Preflight checks
# --------------------------------------------------------------------------
def controller_files(cfg):
    """Files deploy.sh needs, relative to gear_sonic_deploy/."""
    c = cfg["controller"]
    return [
        c["model"] + "_encoder.onnx",
        c["model"] + "_decoder.onnx",
        c["obs_config"],
        c.get("planner") or DEFAULT_PLANNER,
    ]


def controller_problems(cfg):
    p = resolve_paths(cfg)
    problems = []
    if not os.path.isfile(os.path.join(p["deploy"], "deploy.sh")):
        return ["SONIC repository not found: %s (Settings > Paths)" % p["sonic"]]
    if not robot_iface(cfg):
        problems.append("No wired interface to the robot found; set it under Settings > Robot network")
    missing_tools = [t for t in ("just", "cmake", "clang") if not shutil.which(t)]
    if missing_tools:
        problems.append(
            "Build tools missing: %s. Install them once: cd %s && bash scripts/install_deps.sh"
            % (", ".join(missing_tools), p["deploy"])
        )
    if not os.path.exists(os.path.join(p["tensorrt"], "lib", "libnvinfer.so")):
        problems.append(
            "TensorRT not found in %s (needs lib/libnvinfer.so; TensorRT 10.13 for CUDA 12.8+ on RTX 50xx). "
            "Settings > Paths > TensorRT_ROOT" % p["tensorrt"]
        )
    arch = "x86_64" if platform.machine() == "x86_64" else "aarch64"
    sdk = os.path.join(p["deploy"], "thirdparty", "unitree_sdk2", "lib", arch, "libunitree_sdk2.a")
    if not os.path.exists(sdk) or is_lfs_pointer(sdk):
        problems.append("Unitree SDK library for %s is missing: %s (run git lfs pull)" % (arch, sdk))
    missing = [f for f in controller_files(cfg) if not os.path.exists(os.path.join(p["deploy"], f))]
    if missing:
        problems.append(
            "Controller model files missing in gear_sonic_deploy/: %s. Download them once: cd %s && "
            "uv run --no-project --with huggingface_hub python download_from_hf.py --sonic-v1-1" % (", ".join(missing), p["sonic"])
        )
    return problems


def external_controller():
    """pid of a g1_deploy_onnx_ref this console did not start (None if there is none)."""
    r = run(["pgrep", "-f", "target/release/g1_deploy_onnx_ref"])
    pids = [int(x) for x in r.stdout.split()]
    if not pids:
        return None
    windows = list_windows()
    ours = set()
    if "controller" in windows:
        ours = set(child_pids(windows["controller"]["pane_pid"]))
    others = [pid for pid in pids if pid not in ours]
    return others[0] if others else None


def code_config_fields(repo):
    """Field names of Psi0ModelConfig in the Psi0 code (None if not found)."""
    try:
        with open(os.path.join(repo, "src", "psi", "config", "model_psi0.py")) as f:
            src = f.read()
    except OSError:
        return None
    m = re.search(r"class Psi0ModelConfig\b.*?(?=\nclass |\Z)", src, re.S)
    return set(re.findall(r"^\s{4}(\w+)\s*:", m.group(0), re.M)) if m else None


def checkpoint_problems(cfg):
    """What is missing for the policy server to start (empty list = fine)."""
    p = resolve_paths(cfg)
    s = cfg["psi"]
    problems = []
    if not os.path.exists(p["psi_python"]):
        problems.append("Psi0 Python not found: %s (create .venv-psi, see INSTALL.md 1.7)" % p["psi_python"])
    script = xpath(s["server_script"], p["psi"])
    if not os.path.exists(script):
        problems.append("Server script not found: %s" % script)
    run_dir = xpath(s["run_dir"]) if s.get("run_dir") else ""
    if not run_dir:
        problems.append("Checkpoint run directory is not set (Settings > Psi-0 policy server)")
        return problems
    if not os.path.isdir(run_dir):
        problems.append("Run directory not found: %s" % run_dir)
        return problems
    for f in ("argv.txt", "run_config.json"):
        if not os.path.exists(os.path.join(run_dir, f)):
            problems.append("%s is missing in the run directory (copy it from the training run)" % f)
    # The checkpoint must be served by the code version that trained it.
    try:
        with open(os.path.join(run_dir, "run_config.json")) as f:
            trained = set(json.load(f).get("model", {}))
    except (OSError, ValueError):
        trained = set()
    known = code_config_fields(p["psi"])
    if trained and known is not None and trained - known:
        problems.append(
            "The checkpoint was trained with different Psi0 code than %s: the code lacks the model options %s. "
            "Serve it with the Psi0 code that trained it (Settings > Paths > Psi0 repository)."
            % (p["psi"], ", ".join(sorted(trained - known)))
        )
    weights = os.path.join(run_dir, "checkpoints", "ckpt_%d" % int(s["ckpt_step"]), "model.safetensors")
    if not os.path.exists(weights):
        problems.append("Weights not found: %s" % weights)
    trt_engine = (s.get("trt_engine") or "").strip()
    if trt_engine:
        plan = xpath(trt_engine)
        meta = os.path.splitext(plan)[0] + ".json"
        if not os.path.exists(plan):
            problems.append("TensorRT engine not found: %s" % plan)
        elif not os.path.exists(meta):
            problems.append("TensorRT engine has no %s next to it" % os.path.basename(meta))
        else:
            try:
                with open(meta) as f:
                    m = json.load(f)
            except (OSError, ValueError):
                m = {}
            if m.get("ckpt_step") != int(s["ckpt_step"]) or os.path.realpath(m.get("checkpoint", "")) != os.path.realpath(
                run_dir
            ):
                problems.append(
                    "TensorRT engine was built from %s step %s, not this checkpoint; rebuild it or clear the setting"
                    % (m.get("checkpoint"), m.get("ckpt_step"))
                )
    return problems


def client_problems(cfg, windows, ports):
    p = resolve_paths(cfg)
    problems = []
    script = os.path.join(p["client_dir"], "psi_rtc_sonic_client.py")
    py = p["client_python"]
    if not (cfg["client"].get("instruction") or "").strip():
        problems.append("The task instruction is empty; use the text the model was trained with")
    if not os.path.exists(script):
        problems.append("Client not found: %s" % script)
    else:
        with open(script) as f:
            src = f.read()
        opts = ("--command-mode", "--camera-type", "--state-format", "--wait-for-start")
        if any(opt not in src for opt in opts):
            problems.append("%s lacks the console patch (%s)" % (script, " / ".join(opts)))
    if not os.path.exists(py):
        problems.append("Python not found: %s" % py)
    elif run([py, "-c", "import websocket"], timeout=20).returncode != 0:
        problems.append("websocket-client is missing: uv pip install --python %s websocket-client" % py)
    if is_running("streamer", windows):  # the PICO streamer publishes controller commands on the same port
        problems.append("The PICO stream (teleop) is running; stop it first (it also drives port %d)" % TOKEN_PORT)
    elif TOKEN_PORT in ports:
        problems.append("Port %d is already in use by another process" % TOKEN_PORT)
    if not is_running("controller", windows):
        problems.append("The controller is not running")
    if int(cfg["psi"]["port"]) not in ports:
        problems.append("The policy server is not listening on port %s yet" % cfg["psi"]["port"])
    return problems


def setup_check(cfg):
    """One-time setup of this PC, as a list of {group, item, ok, detail}."""
    p = resolve_paths(cfg)
    out = []

    def add(group, item, ok, detail=""):
        out.append({"group": group, "item": item, "ok": bool(ok), "detail": detail})

    add("System", "tmux", shutil.which("tmux"), "" if shutil.which("tmux") else "sudo apt install tmux")
    iface = robot_iface(cfg)
    add("System", "Robot network interface", iface, iface or "connect the robot cable, or set it under Settings")
    for venv, installer, need in (
        (".venv_teleop", "install_scripts/install_pico.sh", "PICO stream, Dex1 monitor, policy client"),
        (".venv_data_collection", "install_scripts/install_data_collection.sh", "recording"),
    ):
        path = os.path.join(p["sonic"], venv, "bin", "python")
        add(
            "SONIC (%s)" % p["sonic"],
            "%s (%s)" % (venv, need),
            os.path.exists(path),
            "" if os.path.exists(path) else "cd %s && bash %s" % (p["sonic"], installer),
        )
    problems = controller_problems(cfg)
    for problem in problems:
        add("Controller", problem, False)
    if not problems:
        add("Controller", "deploy.sh, build tools, TensorRT, Unitree SDK, model files", True)
    if platform.machine() == "x86_64":
        pico_ok = os.access(os.path.join(PICO_SERVICE_DIR, "RoboticsServiceProcess"), os.X_OK)
        add(
            "Teleop",
            "XRoboToolkit PC Service",
            pico_ok,
            "" if pico_ok else "install XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb (see console/README.md)",
        )
    add(
        "Deploy",
        "Psi0 Python (%s)" % p["psi_python"],
        os.path.exists(p["psi_python"]),
        "" if os.path.exists(p["psi_python"]) else "create .venv-psi in %s (INSTALL.md 1.7)" % p["psi"],
    )
    py = p["client_python"]
    ws = os.path.exists(py) and run([py, "-c", "import websocket"], timeout=20).returncode == 0
    add(
        "Deploy",
        "websocket-client in %s" % py,
        ws,
        "" if ws else "uv pip install --python %s websocket-client" % py,
    )
    return {"checks": out}


# --------------------------------------------------------------------------
# Component commands
# --------------------------------------------------------------------------
def start_component(cfg, name):
    p = resolve_paths(cfg)
    sonic = p["sonic"]
    windows = list_windows()

    if name == "pico_service":
        env, unset = {}, ["DISPLAY", "WAYLAND_DISPLAY"]
        display = (cfg["pico"].get("display") or "").strip()
        if display:
            env["DISPLAY"] = display
            unset = ["WAYLAND_DISPLAY"]
        else:
            env["QT_QPA_PLATFORM"] = "offscreen"
        if platform.machine() != "x86_64":  # Jetson: the repository's ARM64 launcher
            return launch(name, sonic, ["bash", "install_scripts/start_pico_service.sh"], env, unset)
        d = PICO_SERVICE_DIR
        if not os.access(os.path.join(d, "RoboticsServiceProcess"), os.X_OK):
            raise CtlError(
                "XRoboToolkit PC Service is not installed in %s. Install "
                "XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb (see console/README.md)." % d
            )
        env.update(
            {
                "LD_LIBRARY_PATH": "%s:%s/lib:%s/SDK/x64" % (d, d, d),
                "QT_PLUGIN_PATH": d + "/plugins",
                "QT_QML_PATH": d + "/qml",
                "QML2_IMPORT_PATH": d + "/qml",
            }
        )
        return launch(name, d, ["./RoboticsServiceProcess"], env, unset)

    if name == "streamer":
        if is_running("policy_client", windows):
            raise CtlError("The Psi-0 policy client is running; stop the policy first (both drive port %d)" % TOKEN_PORT)
        py = venv_python(sonic, ".venv_teleop", "install_scripts/install_pico.sh")
        return launch(name, sonic, [py, "-u", "gear_sonic/scripts/pico_manager_thread_server.py", "--manager"])

    if name == "controller":
        if is_running("controller", windows):
            raise CtlError("controller is already running")
        pid = external_controller()
        if pid:
            raise CtlError("Only one controller may drive the robot: g1_deploy_onnx_ref is already running (pid %d)" % pid)
        problems = controller_problems(cfg)
        if problems:
            raise CtlError("\n".join(problems))
        c = cfg["controller"]
        argv = [
            "./deploy.sh",
            "--cp",
            c["model"],
            "--obs-config",
            c["obs_config"],
            "--input-type",
            "zmq_manager",  # the PICO streamer and the policy client both speak zmq_manager
            "--output-type",
            "zmq",
            "--hand-type",
            c["hand_type"],
        ]
        if c.get("planner"):
            argv += ["--planner", c["planner"]]
        if c.get("motion_data"):
            argv += ["--motion-data", c["motion_data"]]
        if c.get("kp_scale"):
            argv += ["--motor-kp-scale", c["kp_scale"]]
        if c.get("kd_scale"):
            argv += ["--motor-kd-scale", c["kd_scale"]]
        argv.append(robot_iface(cfg))  # deploy.sh: last positional is the interface
        info = launch(name, p["deploy"], argv, {"TensorRT_ROOT": p["tensorrt"]})
        if c["hand_type"] == "dex1" and not is_running("dex1_monitor"):
            try:
                start_component(cfg, "dex1_monitor")
            except CtlError as e:  # the controller itself started; report the monitor problem only
                info["warning"] = "Dex1 monitor not started: %s" % e
        return info

    if name == "dex1_monitor":
        # Listens to rt/dex1/*/state, published by dex1_1_service on the robot's PC2.
        py = venv_python(sonic, ".venv_teleop", "install_scripts/install_pico.sh")
        iface = robot_iface(cfg)
        if not iface:
            raise CtlError("No robot network interface (Settings > Robot network)")
        return launch(name, sonic, [py, "-u", CTL_PATH, "_dex1mon", iface])

    if name == "recorder":
        r = cfg["recorder"]
        py = venv_python(sonic, ".venv_data_collection", "install_scripts/install_data_collection.sh")
        argv = [
            py,
            "-u",
            "gear_sonic/scripts/run_data_exporter.py",
            "--task-prompt",
            r["task_prompt"],
            "--root-output-dir",
            xpath(r["output_dir"]),
            "--camera-host",
            cfg["pc2"]["host"],
            "--camera-port",
            str(cfg["camera"]["port"]),
            "--sonic-zmq-host",
            "127.0.0.1",
            "--state-zmq-host",
            "127.0.0.1",
            "--data-collection-frequency",
            str(r["frequency"]),
            "--no-record-wrist-cameras",
            "--text-to-speech" if r["tts"] else "--no-text-to-speech",
        ]
        if r.get("dataset_name"):
            argv += ["--dataset-name", r["dataset_name"]]
        info = launch(name, sonic, argv)
        if not is_running("keys"):
            start_component(cfg, "keys")
        return info

    if name == "keys":
        py = venv_python(sonic, ".venv_data_collection", "install_scripts/install_data_collection.sh")
        return launch(name, sonic, [py, "-u", CTL_PATH, "_keypub"])

    if name == "policy_server":
        problems = checkpoint_problems(cfg)
        s = cfg["psi"]
        if int(s["port"]) in listening_ports():
            problems.append("Port %s is already in use" % s["port"])
        if problems:
            raise CtlError("\n".join(problems))
        argv = [
            p["psi_python"],
            "-u",
            xpath(s["server_script"], p["psi"]),
            "--host",
            str(s["host"]),
            "--port",
            str(s["port"]),
            "--action_exec_horizon",
            str(s["action_exec_horizon"]),
            "--policy",
            "psi",
            "--rtc",
            "--run-dir",
            xpath(s["run_dir"]),
            "--ckpt-step",
            str(int(s["ckpt_step"])),
        ]
        if (s.get("trt_engine") or "").strip():
            argv += ["--trt-action-head", xpath(s["trt_engine"].strip())]
        # PYTHONPATH makes `import psi` use this repo's code, not the copy installed in the venv.
        env = {"PYTHONPATH": os.path.join(p["psi"], "src"), "CUDA_VISIBLE_DEVICES": str(s["gpu"])}
        return launch(name, p["psi"], argv, env)

    if name == "policy_client":
        problems = client_problems(cfg, windows, listening_ports())
        if problems:
            raise CtlError("\n".join(problems))
        c, s = cfg["client"], cfg["psi"]
        script = xpath(s["server_script"], p["psi"])
        argv = [
            p["client_python"],
            "-u",
            "psi_rtc_sonic_client.py",
            "--host",
            "127.0.0.1",
            "--port",
            str(s["port"]),
            "--command-mode",
            "stream",
            "--wait-for-start",  # standby: 'stand' starts control, 'go' starts the policy
            "--camera-type",
            "composed",
            "--camera-host",
            cfg["pc2"]["host"],
            "--camera-port",
            str(cfg["camera"]["port"]),
            "--state-history-length",
            str(c["state_history"]),
            # serve_psi0_sonic.py takes a 1-D state; older servers take (N, Ds).
            "--state-format",
            "latest" if os.path.basename(script) == "serve_psi0_sonic.py" else "stacked",
            "--instruction",
            c["instruction"].strip(),
        ]
        return launch(name, p["client_dir"], argv)

    raise CtlError("unknown component: %s" % name)


# --------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------
CONTROLLER_MARKERS = [
    (r"Proceed with deployment\?", "await_confirm"),
    (r"Starting deployment", "starting"),
    (r"LowState is not available", "waiting_robot"),
    (r"Init Done", "ready"),
    (r"transitioning to CONTROL state", "control"),
    (r"Switched to: PLANNER mode", "control"),
    (r"Switched to: STREAMED MOTION mode", "streaming"),
    (r"EMERGENCY STOP", "estop"),
    (r"Safety check failed|Stopping control system", "error"),
    (r"Deployment cancelled", "cancelled"),
]
RECORDER_MARKERS = [
    (r"Waiting for robot_config", "waiting_controller"),
    (r"Recording to ", "idle"),
    (r"Waiting for message\. Avail msg: proprio (\w+) \| image (\w+)", "waiting_data"),
    (r"Started recording (\d+)", "recording"),
    (r"Stopping recording, preparing to save", "saving"),
    (r"Finished saving episode|Saved episode and back to idle state|Skipping save", "idle"),
    (r"Discarded episode", "idle"),
    (r"Error saving episode", "error"),
]
SERVER_MARKERS = [
    (r"loading action model", "loading"),
    (r"Uvicorn running on", "ready"),
    (r"\[WebSocket\] Client connected", "serving"),
    (r"\[WebSocket\] Client disconnected", "ready"),
    (r"Inference loop crashed|\[FATAL\]", "error"),
]
# Policy client: what it does with the robot ...
CLIENT_MODE_MARKERS = [
    (r"\[client\] STANDBY:", "standby"),
    (r"\[client\] STAND:", "standing"),
    (r"\[client\] STREAMING", "streaming"),
    (r"\[client\] HOLD", "holding"),
    (r"\[client\] RESUME", "resuming"),
    (r"\[client\] OBSERVATION LOOP STOPPED", "obs_failed"),
]
# ... and how its links (server, robot state, camera) are doing.
CLIENT_LINK_MARKERS = [
    (r"\[client\] Connecting to", "connecting"),
    (r"\[client\] Connected, starting observation loop", "connected"),
    (r"\[client\] No robot state yet", "waiting_state"),
    (r"\[client\] Received action", "receiving"),
    (r"No fresh '\w+' image", "camera_error"),
    (r"\[client\] Connection closed|WebSocket error", "closed"),
]
# Per-step lines hidden from the console's log view (still in the log file).
NOISE_RE = re.compile(
    r"recv_action interval|send interval|Received action, version|Image latency for|"
    r"receive_obs interval|send_action interval|\[inference\]\s+latency|latency=[0-9.]+s\s+executed=|"
    r"slower than the delay budget|image dict keys|image keys:|Instruction: "
)


def log_text(name, window):
    """Tail of a component log without ANSI escapes."""
    return ANSI_RE.sub("", tail_bytes(log_path(name), window).decode("utf-8", errors="replace"))


def last_marker(name, markers, window=1_500_000):
    text = log_text(name, window)
    best_pos, best_phase, best_match = -1, None, None
    for rx, phase in markers:
        for m in re.finditer(rx, text):
            if m.start() > best_pos:
                best_pos, best_phase, best_match = m.start(), phase, m
    return best_phase, best_match


def last_number(name, rx, window=200_000):
    found = re.findall(rx, log_text(name, window))
    try:
        return float(found[-1]) if found else None
    except ValueError:
        return None


def first_in_log(name, rx):
    r = run(["grep", "-a", "-m1", "-o", "-E", rx, log_path(name)])
    return r.stdout.strip()


def session_info(path):
    info = {"path": path, "name": os.path.basename(path.rstrip("/"))}
    try:
        with open(os.path.join(path, "meta", "info.json")) as f:
            meta = json.load(f)
        info["episodes"] = meta.get("total_episodes", 0)
        info["discarded"] = len(meta.get("discarded_episode_indices", []))
        info["frames"] = meta.get("total_frames", 0)
        info["fps"] = meta.get("fps")
    except (OSError, ValueError):
        info["episodes"] = info["discarded"] = info["frames"] = 0
        info["fps"] = None
    return info


def dex1_status(monitor_running):
    """Age (s) and position of the last rt/dex1/{left,right}/state message, if the monitor runs."""
    info = {"monitor": monitor_running, "left": None, "right": None}
    if not monitor_running:
        return info
    try:
        with open(DEX1_STATE_FILE) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return info
    now = time.time()
    for side in ("left", "right"):
        s = data.get(side)
        if s:
            info[side] = {"age": round(now - s["t"], 2), "q": s.get("q")}
    return info


def status(cfg):
    windows = list_windows()
    ports = listening_ports()
    addrs = ipv4_addresses()
    comps = {}
    for name in COMPONENTS:
        running = is_running(name, windows)
        code = read_text(exit_file(name)) if name in windows and not running else ""
        comps[name] = {
            "window": name in windows,
            "running": running,
            "exit_code": int(code) if code.lstrip("-").isdigit() else None,
            "phase": "running" if running else ("exited" if name in windows else "off"),
            "log": os.path.realpath(log_path(name)) if os.path.exists(log_path(name)) else "",
        }

    if comps["pico_service"]["running"]:
        comps["pico_service"]["phase"] = "listening" if PICO_SERVICE_PORT in ports else "starting"
    if comps["streamer"]["running"]:
        comps["streamer"]["phase"] = "publishing" if TOKEN_PORT in ports else "starting"

    ctrl = comps["controller"]
    if ctrl["window"]:
        phase, _ = last_marker("controller", CONTROLLER_MARKERS)
        if ctrl["running"]:
            ctrl["phase"] = phase or "starting"
        elif phase in ("estop", "error", "cancelled"):
            ctrl["phase"] = phase

    rec = comps["recorder"]
    recorder = {"session_dir": "", "episode_index": None}
    if rec["window"]:
        match = first_in_log("recorder", r"Recording to [^[:cntrl:]]+")
        if match:
            recorder["session_dir"] = match[len("Recording to ") :].strip()
            recorder.update({k: v for k, v in session_info(recorder["session_dir"]).items() if k != "path"})
        if rec["running"]:
            phase, m = last_marker("recorder", RECORDER_MARKERS)
            rec["phase"] = phase or "starting"
            if phase == "recording" and m and m.groups():
                recorder["episode_index"] = int(m.group(1))
            if phase == "waiting_data" and m:
                recorder["missing"] = [
                    n for n, avail in (("robot_state", m.group(1)), ("image", m.group(2))) if avail != "True"
                ]

    srv = comps["policy_server"]
    psi_port = int(cfg["psi"]["port"])
    if srv["running"]:
        phase, _ = last_marker("policy_server", SERVER_MARKERS)
        if psi_port not in ports:
            srv["phase"] = "error" if phase == "error" else "loading"
        else:
            srv["phase"] = phase if phase in ("serving", "error") else "ready"
        latency = last_number("policy_server", r"latency=([0-9.]+)s\s")
        srv["latency_ms"] = None if latency is None else round(latency * 1000)
        srv["over_budget"] = "slower than the delay budget" in log_text("policy_server", 100_000)
        text = log_text("policy_server", 2_000_000)
        srv["trt"] = "fallback" if "[TensorRT] not used" in text else "on" if "[TensorRT] in use" in text else None
    srv["problems"] = checkpoint_problems(cfg)

    cli = comps["policy_client"]
    if cli["running"]:
        mode, _ = last_marker("policy_client", CLIENT_MODE_MARKERS)
        link, _ = last_marker("policy_client", CLIENT_LINK_MARKERS)
        cli["link"] = link
        cli["phase"] = link if link in ("closed", "camera_error") and mode != "obs_failed" else (mode or "starting")
        interval = last_number("policy_client", r"recv_action interval: ([0-9.]+)s")
        cli["action_hz"] = round(1.0 / interval, 1) if interval else None

    net = net_status(cfg, addrs)
    cam_port = int(cfg["camera"]["port"])
    return {
        "ok": True,
        "time": time.time(),
        "host": os.uname().nodename,
        "arch": platform.machine(),
        "session": session_exists(),
        "components": comps,
        "teleop_running": [n for n in TELEOP_ONLY if comps[n]["running"]],
        "deploy_running": [n for n in DEPLOY_ONLY if comps[n]["running"]],
        "ports": {str(x): (x in ports) for x in (TOKEN_PORT, STATE_PORT, psi_port, PICO_SERVICE_PORT)},
        "net": net,
        "ips": addrs,
        "pico": {"headset_peers": pico_peers()},
        "camera": {
            "host": cfg["pc2"]["host"],
            "port": cam_port,
            "reachable": net["carrier"] and tcp_open(cfg["pc2"]["host"], cam_port),
        },
        "recorder": recorder,
        "dex1": dex1_status(comps["dex1_monitor"]["running"]),
        "external_controller": None if ctrl["running"] else external_controller(),
        "controller_problems": [] if ctrl["running"] else controller_problems(cfg),
        "checkpoint": {"run_dir": cfg["psi"].get("run_dir", ""), "ckpt_step": int(cfg["psi"]["ckpt_step"])},
    }


# --------------------------------------------------------------------------
# Other actions
# --------------------------------------------------------------------------
def fast_estop():
    """Fastest path: type 'O' into the controller's tmux window."""
    r = run(["tmux", "send-keys", "-t", target("controller"), "O"], timeout=3)
    if r.returncode != 0:
        raise CtlError(r.stderr.strip() or "tmux send-keys failed")


def estop(send=True, wait=2.0):
    """Send 'O' to the controller, wait until its log confirms the stop, then stop the policy client."""
    result = {"sent": False, "confirmed": False}
    if not is_running("controller"):
        result["note"] = "controller is not running"
    else:
        if send:
            tmux("send-keys", "-t", target("controller"), "O", check=False)
        result["sent"] = True
        deadline = time.time() + wait
        while True:
            if b"EMERGENCY STOP" in tail_bytes(log_path("controller"), 300_000):
                result["confirmed"] = True
                break
            if not is_running("controller"):
                result.update(confirmed=True, note="controller exited")
                break
            if time.time() > deadline:
                break
            time.sleep(0.05)
    # The client would otherwise keep publishing and could start control again on Resume.
    if is_running("policy_client"):
        tmux("send-keys", "-t", target("policy_client"), "C-c", check=False)
        result["client_stopped"] = True
    return result


def confirm_deploy():
    if not is_running("controller"):
        raise CtlError("controller is not running")
    phase, _ = last_marker("controller", CONTROLLER_MARKERS)
    if phase != "await_confirm":
        raise CtlError("controller is not waiting for confirmation (phase: %s)" % phase)
    tmux("send-keys", "-t", target("controller"), "C-u", "Y", "Enter", check=False)
    return {"confirmed": True}


def episode(action):
    if not is_running("recorder"):
        raise CtlError("recorder is not running")
    if not is_running("keys"):
        raise CtlError("keyboard publisher is not running; restart the recorder")
    key = {"toggle": "c", "discard": "x"}[action]
    tmux("send-keys", "-t", target("keys"), key, "Enter", check=False)
    return {"sent": key}


def client_command(action):
    if not is_running("policy_client"):
        raise CtlError("the policy client is not running")
    key = {"hold": "h", "resume": "r", "go": "g"}[action]
    tmux("send-keys", "-t", target("policy_client"), key, "Enter", check=False)
    return {"sent": action}


def wait_log(name, rx, timeout):
    """Wait until the component's current log matches rx; False on timeout or if it exits."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if re.search(rx, log_text(name, 2_000_000)):
            return True
        if not is_running(name):
            return False
        time.sleep(0.1)
    return False


def stand(cfg):
    """Make the robot stand: start the policy client in standby if needed, then start control.

    Equivalent of ']' in the official zmq-input flow, done through zmq_manager's command topic:
    the controller leaves its default pose and the planner keeps the robot standing. Policy
    actions are not sent until 'go'.
    """
    windows = list_windows()
    if not is_running("controller", windows):
        raise CtlError("The controller is not running")
    phase, _ = last_marker("controller", CONTROLLER_MARKERS)
    if phase in ("control", "streaming"):
        return {"stood": True, "note": "the robot is already in control"}
    if phase != "ready":
        raise CtlError("The controller is not ready (state: %s); wait until it shows Ready (default pose)" % phase)
    info = {}
    if not is_running("policy_client", windows):
        info = start_component(cfg, "policy_client")
    # The client first waits for robot state (up to 15 s), then announces STANDBY.
    if not wait_log("policy_client", r"\[client\] STANDBY:|\[client\] STAND:", 25):
        raise CtlError("The policy client did not reach standby (see Logs > Policy client)")
    if not re.search(r"\[client\] STAND:", log_text("policy_client", 2_000_000)):
        tmux("send-keys", "-t", target("policy_client"), "s", "Enter", check=False)
        if not wait_log("policy_client", r"\[client\] STAND:", 5):
            raise CtlError("The policy client did not confirm the stand command (see Logs > Policy client)")
    return dict(info, stood=True)


def net_up(iface, cidr):
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    for cmd in (["ip", "link", "set", iface, "up"], ["ip", "addr", "replace", cidr, "dev", iface]):
        r = run(prefix + cmd)
        if r.returncode != 0:
            if "password" in r.stderr.lower():
                return {"ok": False, "error": "sudo_password_required"}
            raise CtlError("%s: %s" % (" ".join(cmd), r.stderr.strip()))
    return {"ok": True}


def logs(name, lines, quiet=False):
    raw = tail_bytes(log_path(name), 2_000_000 if quiet else 400_000)
    out = clean_lines(raw)
    if quiet:
        out = [line for line in out if not NOISE_RE.search(line)]
    return {
        "name": name,
        "path": os.path.realpath(log_path(name)) if os.path.exists(log_path(name)) else "",
        "lines": out[-lines:],
    }


def sessions(cfg, limit=50):
    root = xpath(cfg["recorder"]["output_dir"])
    if not os.path.isdir(root):
        return {"root": root, "sessions": []}
    dirs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "meta"))]
    dirs.sort(key=os.path.getmtime, reverse=True)
    out = []
    for d in dirs[:limit]:
        info = session_info(d)
        info["mtime"] = os.path.getmtime(d)
        r = run(["du", "-sb", d], timeout=20)
        info["bytes"] = int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else None
        out.append(info)
    return {"root": root, "sessions": out}


def preview_command(cfg, fps):
    """argv of a local process that streams the PC2 camera's ego view as [swap:u8][len:u32][jpeg] frames."""
    sonic = resolve_paths(cfg)["sonic"]
    for venv in (".venv_teleop", ".venv_data_collection", ".venv_camera"):
        py = os.path.join(sonic, venv, "bin", "python")
        if os.path.exists(py):
            return [py, "-u", CTL_PATH, "_preview", cfg["pc2"]["host"], str(cfg["camera"]["port"]), str(fps)]
    raise CtlError("no SONIC venv with pyzmq/msgpack found for the preview (.venv_teleop)")


# --------------------------------------------------------------------------
# Workers run inside a SONIC venv (they need pyzmq / msgpack / unitree_sdk2py)
# --------------------------------------------------------------------------
def keypub_worker():
    import zmq

    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind("tcp://127.0.0.1:%d" % KEYBOARD_PORT)
    print("Episode key publisher on port %d: c = start/stop episode, x = discard" % KEYBOARD_PORT, flush=True)
    for line in sys.stdin:
        key = line.strip()
        if key:
            pub.send_string(key)
            print("sent: %s" % key, flush=True)


def dex1_monitor_worker(iface):
    """Record when rt/dex1/{left,right}/state last arrived (runs in .venv_teleop)."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_

    os.makedirs(RUN_DIR, exist_ok=True)
    ChannelFactoryInitialize(0, iface)
    latest = {"left": None, "right": None}

    def handler(side):
        def on_msg(msg):
            q = float(msg.states[0].q) if msg.states else None
            latest[side] = {"t": time.time(), "q": q}

        return on_msg

    subscribers = []
    for side in ("left", "right"):
        sub = ChannelSubscriber("rt/dex1/%s/state" % side, MotorStates_)
        sub.Init(handler(side), 1)
        subscribers.append(sub)
    print("Listening to rt/dex1/{left,right}/state on %s" % iface, flush=True)
    last_print = 0.0
    while True:
        tmp = DEX1_STATE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(latest, f)
        os.replace(tmp, DEX1_STATE_FILE)
        if time.time() - last_print > 5:
            last_print = time.time()
            parts = []
            for side in ("left", "right"):
                s = latest[side]
                if not s:
                    parts.append("%s: no data" % side)
                else:
                    q = "?" if s["q"] is None else "%.2f" % s["q"]
                    parts.append("%s: q=%s, %.1fs ago" % (side, q, time.time() - s["t"]))
            print(" | ".join(parts), flush=True)
        time.sleep(0.25)


def preview_worker(host, port, fps):
    """Stream the camera server's ego_view JPEGs to stdout: [swap:u8][len:u32][jpeg]."""
    import msgpack
    import zmq

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.RCVTIMEO, 1000)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect("tcp://%s:%d" % (host, port))
    out = sys.stdout.buffer
    period = 1.0 / max(fps, 1)
    while True:
        t0 = time.time()
        try:
            msg = msgpack.unpackb(sub.recv(), raw=False)
            images = msg.get("images", {})
            key = "ego_view" if "ego_view" in images else next(iter(images), None)
            img = images.get(key) if key else None
            if isinstance(img, str):  # base64 JPEG encoded from an RGB array
                frame, swap = base64.b64decode(img), 1
            elif isinstance(img, (bytes, bytearray)):  # on-device MJPEG, true colors
                frame, swap = bytes(img), 0
            else:
                frame, swap = b"", 0
        except zmq.Again:
            frame, swap = b"", 0
        out.write(struct.pack(">BI", swap, len(frame)) + frame)
        out.flush()
        time.sleep(max(0.0, period - (time.time() - t0)))


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="what is missing on this PC")
    sub.add_parser("status")
    s = sub.add_parser("start")
    s.add_argument("name", choices=COMPONENTS)
    s = sub.add_parser("stop")
    s.add_argument("name", choices=COMPONENTS)
    sub.add_parser("stop-all")
    s = sub.add_parser("estop")
    s.add_argument("--no-send", action="store_true", help="only wait for confirmation")
    s.add_argument("--wait", type=float, default=2.0)
    sub.add_parser("confirm-deploy")
    s = sub.add_parser("episode")
    s.add_argument("action", choices=["toggle", "discard"])
    s = sub.add_parser("client-cmd")
    s.add_argument("action", choices=["hold", "resume", "go"])
    sub.add_parser("stand")
    s = sub.add_parser("net-up")
    s.add_argument("iface")
    s.add_argument("cidr")
    s = sub.add_parser("logs")
    s.add_argument("name", choices=COMPONENTS)
    s.add_argument("--lines", type=int, default=300)
    s.add_argument("--quiet", action="store_true", help="hide per-step lines")
    s = sub.add_parser("sessions")
    s.add_argument("--limit", type=int, default=50)
    sub.add_parser("config")
    sub.add_parser("_keypub")
    s = sub.add_parser("_preview")
    s.add_argument("host")
    s.add_argument("port", type=int)
    s.add_argument("fps", type=float)
    s = sub.add_parser("_dex1mon")
    s.add_argument("iface")
    args = p.parse_args()

    if args.cmd == "_keypub":
        return keypub_worker()
    if args.cmd == "_preview":
        return preview_worker(args.host, args.port, args.fps)
    if args.cmd == "_dex1mon":
        return dex1_monitor_worker(args.iface)

    try:
        if args.cmd == "net-up":  # may run as root via sudo; needs no config
            result = net_up(args.iface, args.cidr)
        else:
            cfg = load_config()
            if args.cmd == "check":
                result = setup_check(cfg)
            elif args.cmd == "status":
                result = status(cfg)
            elif args.cmd == "start":
                result = start_component(cfg, args.name)
            elif args.cmd == "stop":
                result = stop_component(args.name)
            elif args.cmd == "stop-all":
                result = {n: stop_component(n) for n in STOP_ORDER}
            elif args.cmd == "estop":
                result = estop(send=not args.no_send, wait=args.wait)
            elif args.cmd == "confirm-deploy":
                result = confirm_deploy()
            elif args.cmd == "episode":
                result = episode(args.action)
            elif args.cmd == "client-cmd":
                result = client_command(args.action)
            elif args.cmd == "stand":
                result = stand(cfg)
            elif args.cmd == "logs":
                result = logs(args.name, args.lines, args.quiet)
            elif args.cmd == "sessions":
                result = sessions(cfg, args.limit)
            elif args.cmd == "config":
                result = dict(cfg, resolved_paths=resolve_paths(cfg))
        result.setdefault("ok", True)
    except CtlError as e:
        result = {"ok": False, "error": str(e)}
    except Exception as e:  # report anything else instead of a traceback
        result = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    print(json.dumps(result, indent=None if args.cmd == "status" else 2, ensure_ascii=False))


if __name__ == "__main__":
    main()
