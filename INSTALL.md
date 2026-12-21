# Installation

Install once on each machine, then follow [README.md](README.md).

## Contents

- [1. Control PC (RTX 5090)](#1-control-pc-rtx-5090)
- [2. PC2 (on the Robot)](#2-pc2-on-the-robot)
- [3. Training Workstation](#3-training-workstation)
- [4. PICO Headset](#4-pico-headset)
- [Troubleshooting](#troubleshooting)

---

## 1. Control PC (RTX 5090)

Ubuntu 22.04 or 24.04, x86_64, wired to the G1.

### 1.1 System Packages

```bash
sudo apt update
sudo apt install -y git git-lfs tmux libxcb-cursor0 curl openssh-server
git lfs install
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal so that `uv` is on the `PATH`. `openssh-server` lets the training workstation copy
data to and from this PC.

---

### 1.2 Clone the Repository

```bash
git clone git@github.com:MichaelLianggg/lilly-pipeline.git
cd lilly-pipeline
git lfs pull
```

All later commands start in `lilly-pipeline/`.

---

### 1.3 NVIDIA Driver, CUDA and TensorRT

1. **Driver** 570 or newer. Check: `nvidia-smi`.

2. **CUDA Toolkit** 12.8 or newer, from [NVIDIA CUDA downloads](https://developer.nvidia.com/cuda-downloads),
   in `/usr/local/cuda`. Ubuntu's `nvidia-cuda-toolkit` package is too old. Check:
   `/usr/local/cuda/bin/nvcc --version`.

3. **TensorRT 10.13**, the TAR package for CUDA 12, from
   [NVIDIA TensorRT 10.x downloads](https://developer.nvidia.com/tensorrt/download/10x) (NVIDIA account).
   Tested: `TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz`.

```bash
tar -xzf TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz -C ~
ln -s ~/TensorRT-10.13.0.35 ~/TensorRT
echo 'export TensorRT_ROOT=$HOME/TensorRT' >> ~/.bashrc
```

> [!WARNING]
> Use exactly TensorRT 10.13. With other versions the planner can output wrong motion, and the robot can
> move dangerously.

---

### 1.4 SONIC Controller and Models

```bash
cd GR00T-WholeBodyControl/gear_sonic_deploy
bash scripts/install_deps.sh
source scripts/setup_env.sh && just build       # optional: checks the build toolchain
cd ..
uv run --no-project --with huggingface_hub python download_from_hf.py --sonic-v1-1
cd ..
```

Check that `GR00T-WholeBodyControl/gear_sonic_deploy/policy/sonic_v1_1/` exists.

---

### 1.5 SONIC Python Environments

```bash
cd GR00T-WholeBodyControl
bash install_scripts/install_pico.sh
bash install_scripts/install_data_collection.sh
uv pip install --python .venv_teleop/bin/python websocket-client
cd ..
```

This creates `.venv_teleop` (PICO stream, Psi-0 policy client) and `.venv_data_collection` (recording,
dataset cleaning).

---

### 1.6 XRoboToolkit PC Service (PICO)

Ubuntu 22.04:

```bash
wget https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
sudo dpkg -i XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
```

Ubuntu 24.04: use `XRoboToolkit_PC_Service_1.0.0_ubuntu_24.04_amd64.deb` from the same release.

---

### 1.7 Psi-0 Environment

```bash
cd Psi0
uv venv .venv-psi --python 3.11
source .venv-psi/bin/activate
GIT_LFS_SKIP_SMUDGE=1 uv sync --group serve --group viz --group psi --index-strategy unsafe-best-match --active
```

Then install torch and flash-attn for the GPU.

RTX 50-series (this PC) or B200:

```bash
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install flash-attn --no-build-isolation
```

Other GPUs (A100, H100, RTX 4090, ...):

```bash
uv pip install flash_attn==2.7.4.post1 --no-build-isolation
```

Check. The second line must print the GPU name and `2.0`:

```bash
python -c "import psi; print(psi.__version__)"
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), (torch.ones(1, device='cuda') + 1).item())"
deactivate
cd ..
```

---

### 1.8 Robot Network

Plug the robot's Ethernet cable into this PC and find the interface name (for example `enp5s0`) with
`ip -br link`. Then, once:

```bash
nmcli con add type ethernet ifname enp5s0 con-name g1-robot ipv4.method manual ipv4.addresses 192.168.123.222/24
nmcli con up g1-robot
```

Check:

```bash
ping -c 1 192.168.123.161     # the robot
ping -c 1 192.168.123.164     # PC2
```

---

### 1.9 Check Setup

```bash
console/start.sh
```

Click **Check setup** (top right). It lists anything still missing on this PC and on PC2, with the
command that fixes it. Run it again after section 2.

---

## 2. PC2 (on the Robot)

```bash
ssh unitree@192.168.123.164
```

PC2 needs internet access for these steps.

### 2.1 Dex1 Gripper Service

Build Unitree's [dex1_1_service](https://github.com/unitreerobotics/dex1_1_service) in
`~/dex1_1_service` as its README describes.

Check that `~/dex1_1_service/bin/dex1_1_gripper_server` exists.

---

### 2.2 Camera Server

On the control PC, in `lilly-pipeline/`, copy the SONIC folder to PC2 (about 220 MB):

```bash
rsync -a --exclude '.venv*' --exclude /GR00T-WholeBodyControl/gear_sonic_deploy \
  --exclude /GR00T-WholeBodyControl/docs GR00T-WholeBodyControl unitree@192.168.123.164:~/
```

On PC2:

```bash
cd ~/GR00T-WholeBodyControl
bash install_scripts/install_camera_server.sh      # answer N to the systemd service question
uv pip install --python .venv_camera/bin/python pyrealsense2
```

If `uv` is not found, log in to PC2 again (the script has just installed it) and repeat the last line.

Test the camera, then stop it with Ctrl+C:

```bash
.venv_camera/bin/python -m gear_sonic.camera.composed_camera --ego-view-camera realsense --port 5555
```

Wait until you see:

```text
[ego_view] Camera initialized successfully
```

If it finds no RealSense or reports a permission error, install the udev rules, then plug the camera in
again:

```bash
sudo wget -O /etc/udev/rules.d/99-realsense-libusb.rules \
  https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

---

## 3. Training Workstation

Linux with an NVIDIA GPU, its driver and CUDA.

### 3.1 System Packages

```bash
sudo apt update
sudo apt install -y git git-lfs ffmpeg jq curl
git lfs install
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal so that `uv` is on the `PATH`.

---

### 3.2 Clone the Repository and Create the Psi-0 Environment

```bash
git clone git@github.com:MichaelLianggg/lilly-pipeline.git
cd lilly-pipeline
```

Create `Psi0/.venv-psi` with the commands of [1.7](#17-psi-0-environment), using the torch and flash-attn
command for this GPU.

---

### 3.3 Settings File

```bash
cd Psi0
cp .env.sample .env
sed -i "s|/hfm|$PWD|g" .env
```

Then set these in `.env`:

| Variable | Value |
|---|---|
| `HF_TOKEN` | A Hugging Face read token, from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `WANDB_API_KEY`, `WANDB_ENTITY` | Your Weights & Biases key and team. Without an account, train with `WANDB_MODE=offline` |

---

### 3.4 Starting Checkpoints

In `Psi0/` (about 6 GB):

```bash
source .venv-psi/bin/activate
set -a && source .env && set +a
for d in pre.fast.1by1.2601091803.ckpt.ego200k.he30k postpre.1by1.pad36.2601131206.ckpt.he30k; do
  python scripts/data/download.py --repo-id=USC-PSI-Lab/psi-model --repo-type=model \
    --remote-dir=psi0/$d --local-dir=.cache/checkpoint/$d
done
```

Check that `.cache/checkpoint/pre.fast.1by1.2601091803.ckpt.ego200k.he30k/model.safetensors` and
`.cache/checkpoint/postpre.1by1.pad36.2601131206.ckpt.he30k/action_header.safetensors` exist.

---

## 4. PICO Headset

1. Turn on **Developer** mode (Settings > Developer, turn **Safeguard** off), and pair and calibrate the
   two ankle motion trackers.

2. In the headset's browser, download and install
   [XRoboToolkit-PICO-1.1.1.apk](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases/download/v1.1.1/XRoboToolkit-PICO-1.1.1.apk).

3. Connect the headset and the control PC to the same network.

4. In the XRoboToolkit app, tick **Head** and **Controller** under Tracking, select **Send** for
   Data/Control, and **Full body** for the PICO motion trackers.

Details: SONIC's [VR Teleop Setup](GR00T-WholeBodyControl/docs/source/getting_started/vr_teleop_setup.md).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Console: `Could not load the Qt platform plugin "xcb"` | `sudo apt install libxcb-cursor0` |
| Console crashes at start (segmentation fault, exit code 139) | Start it with `console/start.sh`, not with `uv run` while conda is active |
| A library in the repository is a small text file | `git lfs pull` |
| torch: `no kernel image is available for execution on the device` | Install the CUDA 12.8 torch build ([1.7](#17-psi-0-environment)); repeat it after every `uv sync` |
| `src/evdev/input.c: fatal error: Python.h: No such file or directory` | `sudo apt install -y python3-dev python3-venv build-essential linux-headers-$(uname -r)` |
| `RuntimeError: Could not load libtorchcodec` | `sudo apt install ffmpeg` |
| `stack(): argument 'tensors' ... must be tuple of Tensors, not Column` | In `.venv-psi`: `uv sync --group psi --active`, then redo the torch step on RTX 50-series |
| `uv sync` fails downloading `lerobot` (Git LFS) | Put `GIT_LFS_SKIP_SMUDGE=1` in front of the command |
| PC2 camera is busy | Another program on PC2 is using the camera; stop it |
