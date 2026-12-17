# Lilly_humanoid

**Unitree G1: teleoperation → training → deployment**

Teleoperate a Unitree G1 with a PICO VR headset to record demonstrations, fine-tune the Ψ₀ (Psi-0) model on them, then deploy the model back on the G1 to perform the task on its own.

```
1. Teleop & record           2. Train                        3. Deploy
PICO + teleop_console   →    convert data + fine-tune Ψ₀  →  deploy_console
(recorded on Thor)           (on a GPU server)               (Ψ₀ controls the G1 from Thor)
```

## Hardware

| Device | Role |
|---|---|
| Unitree G1 + Dex1 grippers | The robot |
| Jetson Thor | Runs the SONIC whole-body controller, the camera, and Ψ₀ inference |
| PICO headset (with XRoboToolkit) | Teleoperation |
| Your PC (Windows / Linux / macOS) | Runs the two GUI consoles, which control Thor over SSH |
| GPU server (80 GB GPUs) | Training |

## Repository layout

| Folder | Contents |
|---|---|
| `GR00T-WholeBodyControl/` | SONIC controller, teleoperation, data recording, **teleop console** `teleop_console/` |
| `Psi0/` | Ψ₀ model, data conversion, training, **deploy console** `deploy_console/` |
| `Psi0/third_party/GR00T-WholeBodyControl/` | Policy client used at deployment, `psi_rtc_sonic_client.py` |

## Step 0: Install (once)

Clone this repository on Thor and on the GPU server.

**Thor:**
```bash
cd GR00T-WholeBodyControl
python download_from_hf.py            # download the SONIC controller models
# then follow GR00T-WholeBodyControl/README.md and docs/ to set up the Docker image, PICO service and camera environment
```

**GPU server** (see the Installation section of `Psi0/README.md` for details):
```bash
cd Psi0
uv venv .venv-psi --python 3.11 && source .venv-psi/bin/activate
GIT_LFS_SKIP_SMUDGE=1 uv sync --group serve --group viz --group psi --index-strategy unsafe-best-match --active
uv pip install flash_attn==2.7.4.post1 --no-build-isolation
cp .env.sample .env                   # fill in your own HF_TOKEN, WANDB_API_KEY, PSI_HOME
```

**Your PC:** you only need [uv](https://docs.astral.sh/uv/). On Windows you can instead double-click `run_console.bat`.

## Step 1: Teleoperate and record data

Open the teleop console on your PC:
```bash
uv run GR00T-WholeBodyControl/teleop_console/teleop_console.py
```
In the window, go through the steps in order: **connect to Thor → configure the robot network → start PICO → start the controller → start the grippers and camera → record**.
Recordings are saved on Thor under `~/sonic_recordings/<dataset name>/`.

Details: [`GR00T-WholeBodyControl/teleop_console/README.md`](GR00T-WholeBodyControl/teleop_console/README.md)

## Step 2: Train

Copy the recordings from Thor to the GPU server, then run in `Psi0/`:

```bash
source .venv-psi/bin/activate && source .env
export task=<dataset name>

# 1) Convert to the Ψ₀ data format and compute statistics
python scripts/data/raw_sonic_to_psi_lerobot.py --data-root=<recording directory> \
    --work-dir=data/sonic/lerobot --repo-id=$task --robot-type=g1
python scripts/data/calc_modality_stats.py --task-dir=data/sonic/lerobot/$task
cp data/sonic/lerobot/$task/meta/stats.json data/sonic/lerobot/$task/meta/stats_psi0.json

# 2) Download the post-trained model
python scripts/data/download.py --repo-id=USC-PSI-Lab/psi-model --repo-type=model \
    --remote-dir=psi0/postpre.sonic1.1.unifolm.2609181726.40k \
    --local-dir=.cache/checkpoint/postpre.sonic1.1.unifolm.2609181726.40k

# 3) Fine-tune
DATA_ROOT=data/sonic/lerobot TRAIN_IDS=$task VAL_IDS=$task \
    bash scripts/train/psi0/finetune-real-sonic-psi0-2.8B-sonic1.1-robust.sh $task
```
To hold out a separate validation set, split the data first with `scripts/data/split_lerobot_train_val.py`, then set `TRAIN_IDS` and `VAL_IDS` to the two parts.

Training options explained: [`Psi0/examples/psi0_for_sonic.md`](Psi0/examples/psi0_for_sonic.md)

## Step 3: Deploy

1. Copy the training run directory to Thor, keeping this layout:
   ```
   <run directory>/
   ├── argv.txt
   ├── run_config.json
   └── checkpoints/ckpt_40000/model.safetensors
   ```
2. Open the deploy console on your PC:
   ```bash
   uv run Psi0/deploy_console/deploy_console.py
   ```
3. Enter the run directory under **Settings**, then go through the steps in order: **connect → configure the robot network → start the grippers → start the camera → start the Ψ₀ server → start the controller → enter the task instruction → Stand up → Start policy**.

Details: [`Psi0/deploy_console/README.md`](Psi0/deploy_console/README.md). For the manual flow without the GUI, see [`Psi0/real/SONIC/DEPLOYMENT.md`](Psi0/real/SONIC/DEPLOYMENT.md).

## Notes

- **Safety:** the robot must hang on the gantry before you start the controller. For an emergency stop, use A+B+X+Y on the PICO or the hardware e-stop. The console's E-stop is only a backup.
- **Paths:** the consoles default to paths on the original author's machine (for example `/home/tracelab/Lly/...`, `~/Psi0`). On first use, change them to your own paths under **Settings**.
- **Deploy with the recording setup:** the controller model, gripper type, camera model and camera mount must be the same at deployment as when the data was recorded.
- **Not included in this repository:** checkpoints, datasets, recordings and virtual environments. Some Git LFS assets that were never downloaded (robot meshes, the x86_64 unitree_sdk2 libraries, etc.) are also missing; they are listed in [`MISSING_LFS_FILES.txt`](MISSING_LFS_FILES.txt) and can be fetched from upstream [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) if needed.

## Credits and licenses

This repository is based on [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) and [physical-superintelligence-lab/Psi0](https://github.com/physical-superintelligence-lab/Psi0). Each folder keeps its upstream license: see `GR00T-WholeBodyControl/LICENSE`, `GR00T-WholeBodyControl/legal/` and `Psi0/LICENSE`.
