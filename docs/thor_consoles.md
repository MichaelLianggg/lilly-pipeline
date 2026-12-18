# Thor consoles (kept for robots with a Jetson Thor)

Before the [G1 Console](../console/README.md), the pipeline ran on a Jetson Thor mounted on the robot.
Two desktop apps on a separate PC drove Thor over SSH. They are kept for that setup and are not
maintained alongside the G1 Console.

| Console | Folder | Use |
|---|---|---|
| Teleop console | [`GR00T-WholeBodyControl/teleop_console/`](../GR00T-WholeBodyControl/teleop_console/README.md) | PICO teleoperation and recording on Thor |
| Deploy console | [`Psi0/deploy_console/`](../Psi0/deploy_console/README.md) | Psi-0 deployment on Thor |
| Deploy console (older copy) | `GR00T-WholeBodyControl/deploy_console/` | An earlier version of `Psi0/deploy_console/`; use that one instead |

## When to use which

| | G1 Console (`console/`) | Thor consoles |
|---|---|---|
| Robot computer | a Linux GPU PC wired to the robot | Jetson Thor on the robot |
| Where the processes run | the same PC as the GUI | Thor, controlled over SSH from another PC |
| Controller | `deploy.sh` directly on the PC | `deploy.sh` in Thor's Docker image (`docker/run-thor-dev.sh`) |
| Camera server | on the robot's PC2 | on Thor |
| Teleop and deploy | one window, two modes | two separate apps |
| tmux session | `g1` (on the PC) | `sonic` (on Thor) |

## Starting them

On the PC that controls Thor (Windows, Linux or macOS), with [uv](https://docs.astral.sh/uv/):

```bash
uv run GR00T-WholeBodyControl/teleop_console/teleop_console.py
uv run Psi0/deploy_console/deploy_console.py
```

On Windows, double-click `run_console.bat` in either folder. Each folder's README covers Thor's setup and
the step-by-step workflow.

## Before you use them again

- **Default settings are from the original machine.** The Thor address (`192.168.50.209`), user
  (`tracelab`) and paths (`/home/tracelab/Lly/...`, `~/Psi0`) are that setup's. Change them under
  **Settings** on first use; they are saved in `~/.sonic_teleop_console.json` and
  `~/.psi_deploy_console.json` on the PC.
- **`Psi0/deploy_console/deploy_console.py` has a PC2 password in its defaults** (`"password": "123"`).
  Clear it under **Settings > Dex1 gripper service** if you would rather be asked each session.
- **Recording rate.** The teleop console now defaults to 30 Hz, which the Psi-0 conversion requires. A
  settings file saved earlier may still hold 50 Hz; check **Settings > Recording > Sample rate**.
- Both consoles share the tmux session `sonic` on Thor, so only one controller can run and the e-stop works
  from either console.
