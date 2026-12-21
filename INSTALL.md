# Installation

This guide sets up the computers the pipeline uses. It follows the official SONIC and Ψ₀ installation
guides (listed under [Sources](#sources)), with the changes this repository makes: everything runs on one
x86_64 Control PC (RTX 5090) instead of a Jetson Thor, the robot has Dex1 grippers, and the head
RealSense camera runs on the robot's PC2.

| Computer | What runs there | Section |
|---|---|---|
| **Control PC (RTX 5090)**: Ubuntu 22.04 or 24.04, x86_64, wired to the G1 | G1 console, SONIC controller, PICO teleoperation, recording, Ψ₀ policy server and client | [1](#1-control-pc-rtx-5090) |
| **PC2**: the G1's own computer, `unitree@192.168.123.164` | Dex1 gripper service, RealSense camera server | [2](#2-pc2-on-the-robot) |
| **Training workstation** | Data conversion, Ψ₀ training | [3](#3-training-workstation) |
| **PICO 4 / 4 Pro** with 2 controllers and 2 motion trackers | Teleoperation | [4](#4-pico-headset) |

Most steps need `sudo` and internet access. When the control PC and PC2 are done, the console's
**Check setup** shows nothing missing.

## 1. Control PC (RTX 5090)

### 1.1 System packages and uv

```bash
sudo apt update
sudo apt install -y git git-lfs tmux libxcb-cursor0 curl
git lfs install
curl -LsSf https://astral.sh/uv/install.sh | sh     # then open a new terminal
```

`tmux` runs the console's processes; `libxcb-cursor0` lets the console window (Qt) open on X11;
[uv](https://docs.astral.sh/uv/) creates all Python environments.

### 1.2 Clone the repository

```bash
git clone git@github.com:MichaelLianggg/lilly-pipeline.git
cd lilly-pipeline
git lfs pull
```

The x86_64 Unitree SDK, DDS and PICO SDK libraries are stored with Git LFS. If one of them is a small
text file after cloning, Git LFS was missing: install it and run `git lfs pull` again. All commands below
start in the repository root.

### 1.3 NVIDIA driver, CUDA and TensorRT

1. **Driver:** RTX 50-series GPUs need driver 570 or newer. Check with `nvidia-smi`.
2. **CUDA Toolkit 12.8 or newer** (the minimum for RTX 50-series), from
   [NVIDIA CUDA downloads](https://developer.nvidia.com/cuda-downloads), installed in `/usr/local/cuda`.
   Ubuntu's own `nvidia-cuda-toolkit` package is too old (CUDA 11.5 on 22.04). Check with
   `/usr/local/cuda/bin/nvcc --version`.
3. **TensorRT 10.13**, TAR package (not DEB) for CUDA 12, from
   [NVIDIA TensorRT 10.x downloads](https://developer.nvidia.com/tensorrt/download/10x) (NVIDIA account,
   about 10 GB). Tested: `TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz`.
   ```bash
   tar -xzf TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz -C ~
   ln -s ~/TensorRT-10.13.0.35 ~/TensorRT
   echo 'export TensorRT_ROOT=$HOME/TensorRT' >> ~/.bashrc
   ```
   The console looks for TensorRT in `~/TensorRT` (change it under **Settings > Paths**).

> [!WARNING]
> Use exactly TensorRT 10.13 on x86_64. SONIC's documentation warns that other versions make the planner
> output wrong motion, which can make the robot move dangerously.

### 1.4 SONIC controller

```bash
cd GR00T-WholeBodyControl/gear_sonic_deploy
bash scripts/install_deps.sh            # clang, cmake, just, ONNX Runtime, ... (uses sudo)
source scripts/setup_env.sh && just build   # optional: build once now to check the toolchain
cd ../..
```

The console starts the controller with `deploy.sh`, which builds it again on every start.

Download the SONIC v1.1 controller and the planner (from
[nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC), public):

```bash
cd GR00T-WholeBodyControl
uv run --no-project --with huggingface_hub python download_from_hf.py --sonic-v1-1
cd ..
```

This writes `gear_sonic_deploy/policy/sonic_v1_1/` and `gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx`.

### 1.5 SONIC Python environments

```bash
cd GR00T-WholeBodyControl
bash install_scripts/install_pico.sh              # .venv_teleop: PICO stream, Dex1 monitor, policy client
bash install_scripts/install_data_collection.sh   # .venv_data_collection: recording (also installs espeak)
uv pip install --python .venv_teleop/bin/python websocket-client   # needed by the Ψ₀ policy client
cd ..
```

Both scripts use a uv-managed Python 3.10. Running one again deletes and recreates its environment.

### 1.6 XRoboToolkit PC Service (PICO)

The PICO headset streams to this service. Ubuntu 22.04:

```bash
wget https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
sudo dpkg -i XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
```

On Ubuntu 24.04, use `XRoboToolkit_PC_Service_1.0.0_ubuntu_24.04_amd64.deb` from the same release. The
console starts the service itself.

### 1.7 Psi-0 environment (policy server)

```bash
cd Psi0
uv venv .venv-psi --python 3.11
source .venv-psi/bin/activate
GIT_LFS_SKIP_SMUDGE=1 uv sync --group serve --group viz --group psi --index-strategy unsafe-best-match --active
```

Then install flash-attn. Which command depends on the GPU:

- **RTX 50-series, B200** (compute capability 12.0 / 10.0): the default torch build does not run on
  them. Install the CUDA 12.8 build of torch, then flash-attn (Ψ₀ troubleshooting, item 5):
  ```bash
  uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install flash-attn --no-build-isolation
  ```
- **Other GPUs** (A100, H100, RTX 4090, ...):
  ```bash
  uv pip install flash_attn==2.7.4.post1 --no-build-isolation
  ```

Check the installation. The last line must print the GPU name and `2.0`:

```bash
python -c "import psi; print(psi.__version__)"
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), (torch.ones(1, device='cuda') + 1).item())"
deactivate
cd ..
```

If torch reports `no kernel image is available`, the GPU needs the CUDA 12.8 build above. A later
`uv sync` puts the default torch build back; repeat the torch and flash-attn step after it.

### 1.8 Robot network

Plug the robot's Ethernet cable into this PC, find the interface name with `ip -br link`, and give it a
fixed address on the robot network once (replace `enp5s0`):

```bash
nmcli con add type ethernet ifname enp5s0 con-name g1-robot ipv4.method manual ipv4.addresses 192.168.123.222/24
nmcli con up g1-robot
ping -c 1 192.168.123.161     # the robot
ping -c 1 192.168.123.164     # PC2
```

Do not use an address that another computer on the robot network already has (a Jetson Thor, if one
is still mounted, uses `.200`). The headset reaches this PC over Wi-Fi or another network, not over this
cable.

### 1.9 Check

```bash
console/start.sh
```

Click **Check setup** (top right). It lists anything still missing on this PC and on PC2, with the
command that fixes it.

## 2. PC2 (on the robot)

Log in with `ssh unitree@192.168.123.164`. PC2 needs internet access for these steps.

### 2.1 Dex1 gripper service

Build Unitree's [dex1_1_service](https://github.com/unitreerobotics/dex1_1_service) as its README
describes, so that `~/dex1_1_service/bin/dex1_1_gripper_server` exists. The console starts it in that
folder with sudo, as `./dex1_1_gripper_server --network eth0`. Change the folder or command under
**Settings > Robot PC2** if yours differ.

### 2.2 Camera server

The camera server needs only part of the SONIC folder. Copy it from the control PC (run this on the control
PC, in the repository root; about 220 MB):

```bash
rsync -a --exclude '.venv*' --exclude /GR00T-WholeBodyControl/gear_sonic_deploy \
    --exclude /GR00T-WholeBodyControl/docs GR00T-WholeBodyControl unitree@192.168.123.164:~/
```

Then, on PC2:

```bash
cd ~/GR00T-WholeBodyControl
bash install_scripts/install_camera_server.sh
```

When the script asks whether to install a **systemd service**, answer **N**. The console starts and stops
the camera server itself, and a service would keep port 5555 busy.

### 2.3 RealSense driver

The script installs the drivers for OAK cameras; the RealSense needs `pyrealsense2`:

```bash
cd ~/GR00T-WholeBodyControl
uv pip install --python .venv_camera/bin/python pyrealsense2
```

Test the camera once by hand, then stop it with Ctrl+C:

```bash
.venv_camera/bin/python -m gear_sonic.camera.composed_camera --ego-view-camera realsense --port 5555
```

It prints the camera's name and serial number, then `Camera initialized successfully`. The RealSense
driver always opens the first RealSense (lowest serial number) at 640×480 and 30 fps; the console's FPS
and device ID settings do not apply to it.

If it finds no RealSense or reports a permission error, install librealsense's udev rules once and plug
the camera in again:

```bash
sudo wget -O /etc/udev/rules.d/99-realsense-libusb.rules \
    https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

If the camera is busy, another program on PC2 is using it; stop that program first.

The camera model, mount and pitch must be the same when recording and when deploying.

## 3. Training workstation

### 3.1 System packages, driver and CUDA

Install an NVIDIA driver and CUDA for the workstation's GPU, then:

```bash
sudo apt install -y git git-lfs ffmpeg
git lfs install
curl -LsSf https://astral.sh/uv/install.sh | sh
```

`ffmpeg` is needed to read the recorded videos during training.

### 3.2 Clone and create the Ψ₀ environment

```bash
git clone git@github.com:MichaelLianggg/lilly-pipeline.git
cd lilly-pipeline
```

Create `.venv-psi` with the commands of [1.7](#17-psi-0-environment-policy-server), from the repository
root, including the flash-attn line for the workstation's GPU type and the check.

### 3.3 Settings file

```bash
cd Psi0
cp .env.sample .env
sed -i "s|/hfm|$PWD|g" .env     # keep Ψ₀'s data and caches in this folder
```

Then edit `.env`:

| Variable | Value |
|---|---|
| `HF_TOKEN` | A Hugging Face read token, from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `WANDB_API_KEY`, `WANDB_ENTITY` | Your Weights & Biases key and team. Without an account, run `export WANDB_MODE=offline` before training |

`.env.sample` points `PSI_HOME`, `DATA_HOME`, `HF_HOME` and the other paths to `/hfm`; the `sed` line moves
them into the `Psi0` folder. Any other folder you can write to also works.

Check that the dataset library loads:

```bash
source .venv-psi/bin/activate
python -c "from psi.data.lerobot.compat import LEROBOT_LAYOUT; print(LEROBOT_LAYOUT)"
```

The starting checkpoints are downloaded in Step 2.3 of the [README](README.md#23-download-the-starting-checkpoints-once).

## 4. PICO headset

Follow SONIC's [VR Teleop Setup](GR00T-WholeBodyControl/docs/source/getting_started/vr_teleop_setup.md)
for the headset. In short:

1. Turn on **Developer** mode (Settings > Developer, turn **Safeguard** off) and pair and calibrate the two
   ankle motion trackers.
2. In the headset's browser, download and install
   [XRoboToolkit-PICO-1.1.1.apk](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/download/v1.1.1/XRoboToolkit-PICO-1.1.1.apk).
3. Connect the headset and the control PC to the same network. In the XRoboToolkit app, enter the control
   PC's IP address (the console shows it in the top bar) next to **PC Service**; the status turns
   **WORKING**.
4. Tick **Head** and **Controller** under Tracking, select **Send** for Data/Control, and **Full body**
   for the PICO motion trackers.

## Troubleshooting

| Problem | Fix |
|---|---|
| Console: `Could not load the Qt platform plugin "xcb"` | `sudo apt install libxcb-cursor0` |
| Console crashes at start (segmentation fault, exit code 139) | Start it with `console/start.sh`. A plain `uv run console/g1_console.py` with conda active builds on conda's Python, whose X11 libraries crash Qt |
| A library in the repository is a small text file | `git lfs pull` |
| torch: `no kernel image is available for execution on the device` | The GPU needs the CUDA 12.8 torch build ([1.7](#17-psi-0-environment-policy-server)) |
| `src/evdev/input.c: fatal error: Python.h: No such file or directory` | `sudo apt install -y python3-dev python3-venv build-essential linux-headers-$(uname -r)` |
| `RuntimeError: Could not load libtorchcodec` | `sudo apt install ffmpeg` |
| `stack(): argument 'tensors' ... must be tuple of Tensors, not Column` | Old `lerobot` in `.venv-psi`: `uv sync --group psi --active`, then redo the torch step on RTX 50-series |
| `uv sync` fails downloading `lerobot` (Git LFS) | Put `GIT_LFS_SKIP_SMUDGE=1` in front of the command |

## Sources

- SONIC (GR00T-WholeBodyControl), in [`GR00T-WholeBodyControl/docs/source/`](GR00T-WholeBodyControl/docs/source/):
  [Installation (Deployment)](GR00T-WholeBodyControl/docs/source/getting_started/installation_deploy.md),
  [Downloading Model Checkpoints](GR00T-WholeBodyControl/docs/source/getting_started/download_models.md),
  [VR Teleop Setup](GR00T-WholeBodyControl/docs/source/getting_started/vr_teleop_setup.md),
  [Data Collection](GR00T-WholeBodyControl/docs/source/tutorials/data_collection.md) (camera server),
  [Dex1 grippers](GR00T-WholeBodyControl/docs/source/tutorials/dex1.md)
- Ψ₀: [`Psi0/README.md`](Psi0/README.md) (Installation, Troubleshootings),
  [Ψ₀ with SONIC and Dex1-1](Psi0/real/SONIC/README.md)
