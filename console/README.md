# G1 Console

A desktop app for the Linux GPU PC (for example an RTX 5090 workstation) that is wired to the G1. In one
window it runs both workflows:

- **Teleop & record**: PICO headset → SONIC controller → recordings for training
- **Deploy Psi-0**: Psi-0 policy server → SONIC controller → the robot does the task on its own

No Jetson Thor is involved. Everything except two services runs on this PC.

```
This PC (x86_64, NVIDIA GPU)                        Robot PC2 (192.168.123.164)
  g1_console.py (GUI)                                 dex1_1_gripper_server     (Dex1 grippers)
  tmux session "g1":                                  composed camera server    (RealSense, port 5555)
    pico_service · streamer · controller                    ▲ started over SSH by this console
    dex1_monitor · recorder · keys                          │
    policy_server · policy_client           ◄── robot network (wired, 192.168.123.0/24) ──►  G1
```

Each process runs in its own window of the tmux session `g1`. Closing the console does not stop
anything; reopen it to take control again, or run `tmux attach -t g1` to watch any process.

## Start

```bash
console/start.sh
```

Run it in a terminal, or double-click it in the file manager and choose **Run**. It installs nothing.
The window needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and, on X11, the system
library `libxcb-cursor0`; if one is missing, the script says which command installs it. The first start
downloads the console's Python packages (Qt, paramiko) into uv's cache.

- The console runs on the system Python (`/usr/bin/python3`). Do not start it with a plain
  `uv run console/g1_console.py` while conda is active: uv then builds on conda's Python, which loads
  conda's own X11 libraries, and Qt crashes (segmentation fault).
- Started by double-click, the console gets the same environment as a terminal (the script reads
  `~/.bashrc`), so the robot processes it starts find CUDA, TensorRT and your other tools. The output
  goes to `~/.g1_console/launcher.log`, and a dialog shows any error.
- Only one console opens at a time; a second start shows a notice instead.

Then click **Check setup** (top right): it lists everything still missing on this PC and on PC2, each
with the command that fixes it.

## One-time setup

Install everything as [`INSTALL.md`](../INSTALL.md) describes: section 1 for this PC, section 2 for PC2.
**Check setup** shows what is still missing. Notes about how the console uses them:

- **Robot network.** The console picks the wired interface automatically. **Configure interface** gives
  it `192.168.123.222/24` until the next reboot or until NetworkManager resets it; the `nmcli` profile in
  INSTALL.md (1.8) keeps the address permanently.
- **PC2 login.** The console logs in to `unitree@192.168.123.164` with the password you enter once per
  session (or save under **Settings > Robot PC2**).
- **Gripper service and camera server.** The console starts and stops both on PC2. The camera server's
  log is `~/.g1_console/camera.log` on PC2 (**Logs > Camera (on PC2)**).
- **Camera.** The camera model, mount and pitch must be the same for recording and deployment. Moving
  the camera from Thor to PC2 does not change the image, as long as the camera itself stays where it is.

## Teleop & record

Click **Teleop & record** at the top, then go down the steps:

1. **Robot network**: cable in, robot on. Turns green when the robot answers ping.
2. **Dex1 grippers**: **Start service** (asks for the PC2 password once).
3. **Camera**: **Start**. Check the image under **Camera preview**.
4. **PICO service**: **Start**. On the headset, enter the *PC Service IP* shown at the top in XRoboToolkit.
5. **PICO stream**: **Start**.
6. **Controller**: **Start**. With the robot on the gantry, the deploy prompt is answered automatically
   and the robot moves to its default pose. Press **A+B+X+Y** on the PICO to start teleoperation.
7. **Recording**: enter the task prompt, **Start**. Then **Left Grip + A** on the PICO (or
   **● Start episode**) starts and stops each episode; **Left Grip + B** (or **Discard episode**)
   discards the one being recorded.

Recordings are saved in `~/sonic_recordings/<session>/` at **30 Hz**, the rate the Psi-0 conversion
expects. The **Recordings** tab lists the sessions (a recording at another rate is shown in red).
**Copy conversion command** copies the README step 17–18 commands for the selected session (without
the cleaning of step 14).

## Deploy Psi-0

Copy the training run directory to this PC (`argv.txt`, `run_config.json`,
`checkpoints/ckpt_<step>/model.safetensors`), set it under **Settings > Psi-0 policy server**, then click
**Deploy Psi-0** at the top:

1. **Robot network**, 2. **Dex1 grippers**, 3. **Camera**: as for teleop.
4. **Psi-0 policy server**: **Start**. Loading takes about a minute; the row turns green when it listens.
5. **Controller**: **Start**. Enter the instruction (the task prompt used for recording) in the **Policy**
   row, then click **Stand up** once the controller shows *Ready*. The robot leaves its default pose and
   the planner keeps it standing.
6. **Policy**: **▶ Start policy**.
   **Hold (F9)** pauses the policy while the planner keeps the robot standing; **Stop policy** ends it
   (the robot goes limp).

Teleop and deployment cannot run at the same time: the PICO stream and the policy client both drive the
controller on port 5556. The console refuses the conflicting start and shows a banner.

## Safety

- The robot hangs on the gantry before you start the controller.
- **E-STOP (F12)** sends `O` to the controller (damping, then exit) and stops the policy client. It works
  as long as this PC is running; the hardware e-stop and PICO A+B+X+Y are still the primary stops.
- **Stop all** stops everything on this PC, controller first. The gripper service and the camera server
  on PC2 keep running; stop them in their rows.

## Command line

`g1ctl.py` does everything the GUI does, with the same settings (`~/.g1_console/settings.json`):

```bash
python3 console/g1ctl.py check               # one-time setup status
python3 console/g1ctl.py status
python3 console/g1ctl.py start controller    # pico_service, streamer, controller, dex1_monitor, recorder, policy_server, ...
python3 console/g1ctl.py estop
python3 console/g1ctl.py stop-all
tmux attach -t g1                            # watch or type into a component window
```

Logs of every run are in `~/.g1_console/logs/`.

## Files

| File | What it does |
|---|---|
| `start.sh` | One-click start: checks what the window needs, then opens the console on the system Python. |
| `g1_console.py` | The GUI (PySide6). Runs under `uv run`, dependencies declared at the top. |
| `g1_console.svg` | The window icon. |
| `g1ctl.py` | Starts, stops and watches the components on this PC in tmux (standard library only). |
| `pc2.py` | SSH to PC2: gripper service and camera server. |

The older consoles that drive a Jetson Thor over SSH are described in
[`docs/thor_consoles.md`](../docs/thor_consoles.md).
