"""SSH link from the G1 console to the robot's PC2 (paramiko): Dex1 gripper service and camera server.

PC2 (192.168.123.164 by default) sits on the robot network, which this PC reaches directly
through its wired interface. Both services run in the background on PC2 and keep running
after the SSH session closes:

* dex1_1_gripper_server (needs sudo), started from settings["pc2"]["dex1_dir"];
* the SONIC composed camera server (python -m gear_sonic.camera.composed_camera) from a
  GR00T-WholeBodyControl checkout on PC2, logging to ~/.g1_console/camera.log there.
"""

import os
import re
import shlex
import threading
import time

import paramiko

# The brackets keep pgrep/pkill from matching the shell that runs them.
DEX1_PATTERN = "[d]ex1_1_gripper_server"
CAMERA_PATTERN = "[g]ear_sonic.camera.composed_camera"
CAMERA_LOG = "~/.g1_console/camera.log"
MARK = "__G1_CONSOLE__"  # separates our output from anything a login script prints
CAMERA_MARKERS = [
    (r"Camera init failed", "retrying"),
    (r"Camera initialized successfully", "starting"),
    (r"failed to initialize after", "error"),
]


class PC2Error(Exception):
    pass


def _exec(client, command, timeout=30.0, stdin_data=None):
    """Run a shell command over an SSH client; returns (exit_code, stdout, stderr).

    stdin is always closed after any data is sent, so login-script prompts
    (such as PC2's ROS version question) read EOF instead of hanging.
    """
    transport = client.get_transport() if client else None
    if not (transport and transport.is_active()):
        raise PC2Error("not connected")
    chan = transport.open_session(timeout=5)
    try:
        chan.settimeout(timeout)
        chan.exec_command(command)
        if stdin_data is not None:
            chan.sendall(stdin_data)
        chan.shutdown_write()
        out, err = bytearray(), bytearray()
        deadline = time.time() + timeout
        while True:
            if chan.recv_ready():
                out += chan.recv(65536)
            elif chan.recv_stderr_ready():
                err += chan.recv_stderr(65536)
            elif chan.exit_status_ready():
                break
            elif time.time() > deadline:
                raise PC2Error("timed out: %s" % command)
            else:
                time.sleep(0.005)
        while chan.recv_ready():
            out += chan.recv(65536)
        while chan.recv_stderr_ready():
            err += chan.recv_stderr(65536)
        return chan.recv_exit_status(), out.decode(errors="replace"), err.decode(errors="replace")
    finally:
        chan.close()


def _after_mark(text):
    return text.split(MARK, 1)[1] if MARK in text else text


def _remote_path(path):
    """Quote a remote path, keeping a leading ~/ expandable."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _procs(text):
    procs = []
    for line in text.strip().splitlines():
        pid, _, cmdline = line.strip().partition(" ")
        if pid.isdigit():
            procs.append({"pid": int(pid), "cmd": cmdline})
    return procs


class PC2:
    def __init__(self):
        self._client = None
        self._key = None
        self._lock = threading.Lock()

    def close(self):
        with self._lock:
            if self._client:
                try:
                    self._client.close()
                except Exception:
                    pass
            self._client = None

    def _connect(self, cfg, timeout=4.0):
        key = tuple(str(cfg.get(k, "")) for k in ("host", "port", "user", "password", "key_file"))
        with self._lock:
            transport = self._client.get_transport() if self._client else None
            if transport and transport.is_active() and self._key == key:
                return self._client
            if self._client:  # settings changed or link dropped: start over
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
            host, port = cfg["host"], int(cfg.get("port") or 22)
            client = paramiko.SSHClient()
            # Robot network: trust PC2 on first use, like `ssh -o StrictHostKeyChecking=accept-new`.
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            kwargs = dict(
                hostname=host,
                port=port,
                username=cfg["user"],
                timeout=timeout,
                banner_timeout=timeout,
                auth_timeout=timeout,
                look_for_keys=not cfg.get("password"),
                allow_agent=not cfg.get("password"),
            )
            if cfg.get("key_file"):
                kwargs["key_filename"] = os.path.expanduser(cfg["key_file"])
            if cfg.get("password"):
                kwargs["password"] = cfg["password"]
            try:
                client.connect(**kwargs)
            except paramiko.AuthenticationException:
                raise PC2Error("PC2 rejected the login for %s@%s (check user and password)" % (cfg["user"], host))
            except OSError as e:
                raise PC2Error(
                    "cannot reach PC2 at %s:%d (%s). Check the robot cable, the robot network row and that the "
                    "robot is on." % (host, port, e)
                )
            client.get_transport().set_keepalive(5)
            self._client, self._key = client, key
            return client

    def run(self, cfg, command, timeout=15.0):
        client = self._connect(cfg)
        try:
            return _exec(client, command, timeout)
        except PC2Error:
            self.close()
            raise

    def _sudo(self, cfg, command):
        if not cfg.get("use_sudo", True):
            return command
        if not cfg.get("password"):
            raise PC2Error("the PC2 password is needed for sudo")
        # printf is a shell builtin, so the password never appears in the process list.
        return "printf '%%s\\n' %s | sudo -S -p '' %s" % (shlex.quote(cfg["password"]), command)

    # ------------------------------------------------------------------
    # Status of both services in one round trip
    # ------------------------------------------------------------------
    def status(self, cfg):
        """{"dex1": {"running", "processes"}, "camera": {"running", "processes", "phase"}}."""
        cmd = "echo %s; pgrep -af %s || true; echo %s; pgrep -af %s || true; echo %s; tail -c 30000 %s 2>/dev/null || true" % (
            MARK,
            shlex.quote(DEX1_PATTERN),
            MARK,
            shlex.quote(CAMERA_PATTERN),
            MARK,
            _remote_path(CAMERA_LOG),
        )
        _, out, _ = self.run(cfg, cmd)
        parts = out.split(MARK)
        dex1 = _procs(parts[1]) if len(parts) > 1 else []
        cam = _procs(parts[2]) if len(parts) > 2 else []
        log = parts[3] if len(parts) > 3 else ""
        phase = None
        best = -1
        for rx, name in CAMERA_MARKERS:
            for m in re.finditer(rx, log):
                if m.start() > best:
                    best, phase = m.start(), name
        return {
            "dex1": {"running": bool(dex1), "processes": dex1},
            "camera": {"running": bool(cam), "processes": cam, "phase": phase},
        }

    # ------------------------------------------------------------------
    # Dex1 gripper service
    # ------------------------------------------------------------------
    def dex1_running(self, cfg):
        _, out, _ = self.run(cfg, "echo %s; pgrep -af %s || true" % (MARK, shlex.quote(DEX1_PATTERN)))
        return _procs(_after_mark(out))

    def dex1_start(self, cfg):
        """Start the gripper server in the background on PC2 (no log); it keeps running after SSH closes."""
        procs = self.dex1_running(cfg)
        if procs:
            return {"running": True, "processes": procs, "started": False, "note": "already running"}
        inner = "nohup setsid %s > /dev/null 2>&1 < /dev/null & echo %s $!" % (cfg["dex1_command"], MARK)
        command = "cd %s && %s" % (_remote_path(cfg["dex1_dir"]), self._sudo(cfg, "sh -c " + shlex.quote(inner)))
        code, out, err = self.run(cfg, command, timeout=20)
        if code != 0 or MARK not in out:
            raise PC2Error("could not start the gripper server: %s" % ((err or out).strip()[-400:] or code))
        time.sleep(2.0)  # let it fail fast if it is going to (wrong interface, no serial device, ...)
        procs = self.dex1_running(cfg)
        if not procs:
            raise PC2Error(
                "the gripper server exited right after starting. Run it by hand on PC2 to see why:\n"
                "cd %s && sudo %s" % (cfg["dex1_dir"], cfg["dex1_command"])
            )
        return {"running": True, "processes": procs, "started": True}

    def dex1_stop(self, cfg):
        # TERM, not INT: a process started with & by a non-interactive shell ignores SIGINT.
        for signal_name, wait in (("TERM", 5.0), ("KILL", 2.0)):
            code, out, err = self.run(cfg, self._sudo(cfg, "pkill -%s -f %s" % (signal_name, shlex.quote(DEX1_PATTERN))))
            if code > 1:  # pkill: 0 = signalled, 1 = nothing matched
                raise PC2Error("could not stop the gripper server: %s" % ((err or out).strip()[-300:] or code))
            deadline = time.time() + wait
            while time.time() < deadline:
                if not self.dex1_running(cfg):
                    return {"stopped": True, "signal": signal_name}
                time.sleep(0.3)
        return {"stopped": False, "note": "the gripper server is still running after SIGKILL"}

    # ------------------------------------------------------------------
    # Camera server
    # ------------------------------------------------------------------
    def camera_running(self, cfg):
        _, out, _ = self.run(cfg, "echo %s; pgrep -af %s || true" % (MARK, shlex.quote(CAMERA_PATTERN)))
        return _procs(_after_mark(out))

    def camera_start(self, cfg, camera):
        """Start the composed camera server on PC2 in the background, logging to ~/.g1_console/camera.log."""
        procs = self.camera_running(cfg)
        if procs:
            return {"running": True, "processes": procs, "started": False, "note": "already running"}
        repo = _remote_path(cfg["camera_repo"])
        py = cfg["camera_python"]
        py_q = shlex.quote(py) if os.path.isabs(py) else py  # relative to the repository
        code, out, _ = self.run(cfg, "cd %s && test -x %s && echo %s" % (repo, py_q, MARK))
        if MARK not in out:
            raise PC2Error(
                "the camera Python %s was not found in %s on PC2. Set up the camera server on PC2 once "
                "(see console/README.md, 'PC2 setup')." % (py, cfg["camera_repo"])
            )
        args = [py_q, "-u", "-m", "gear_sonic.camera.composed_camera", "--ego-view-camera", camera["type"],
                "--fps", str(camera["fps"]), "--port", str(camera["port"])]
        if camera.get("device_id"):
            args += ["--ego-view-device-id", shlex.quote(str(camera["device_id"]))]
        log = _remote_path(CAMERA_LOG)
        header = shlex.quote("[g1_console] %s start: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(args)))
        command = 'mkdir -p "$HOME/.g1_console" && cd %s && echo %s > %s && { nohup setsid %s >> %s 2>&1 < /dev/null & echo %s $!; }' % (
            repo,
            header,
            log,
            " ".join(args),
            log,
            MARK,
        )
        code, out, err = self.run(cfg, command, timeout=20)
        if MARK not in out:
            raise PC2Error("could not start the camera server: %s" % ((err or out).strip()[-400:] or code))
        time.sleep(3.0)
        procs = self.camera_running(cfg)
        if not procs:
            raise PC2Error(
                "the camera server exited right after starting. Last lines of %s on PC2:\n%s"
                % (CAMERA_LOG, "\n".join(self.camera_logs(cfg, 15)["lines"]))
            )
        return {"running": True, "processes": procs, "started": True}

    def camera_stop(self, cfg):
        for signal_name, wait in (("TERM", 6.0), ("KILL", 2.0)):
            code, out, err = self.run(cfg, "pkill -%s -f %s" % (signal_name, shlex.quote(CAMERA_PATTERN)))
            if code > 1:
                raise PC2Error("could not stop the camera server: %s" % ((err or out).strip()[-300:] or code))
            deadline = time.time() + wait
            while time.time() < deadline:
                if not self.camera_running(cfg):
                    return {"stopped": True, "signal": signal_name}
                time.sleep(0.3)
        return {"stopped": False, "note": "the camera server is still running after SIGKILL"}

    def camera_logs(self, cfg, lines=300):
        _, out, _ = self.run(cfg, "echo %s; tail -n %d %s 2>/dev/null || true" % (MARK, int(lines), _remote_path(CAMERA_LOG)))
        text = _after_mark(out)
        return {"path": "PC2:" + CAMERA_LOG, "lines": [ln.split("\r")[-1] for ln in text.strip("\n").split("\n")]}
