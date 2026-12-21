# Lilly_humanoid

**Unitree G1: teleoperation → training → deployment**

Teleoperate a Unitree G1 with a PICO VR headset to record demonstrations, fine-tune the Ψ₀ (Psi-0) model on them, then deploy the model back on the G1 to perform the task on its own.

## Workflow

Install everything once first ([Step 0](#step-0-install-once)). Then each step produces the data the next
step uses:

![Workflow: record demonstrations on the control PC, copy the recordings to the training workstation, convert them, fine-tune Psi-0, copy the trained model back to the control PC, and deploy it on the G1](docs/workflow.svg)

## Hardware

| Device | Role |
|---|---|
| Unitree G1 + Dex1 grippers | The robot. Its PC2 runs the Dex1 gripper service and the head camera (RealSense) server |
| Control PC (RTX 5090): Linux GPU PC, wired to the G1 | Runs the G1 console, the SONIC whole-body controller, PICO teleoperation, recording and Ψ₀ inference |
| PICO headset (with XRoboToolkit) | Teleoperation |
| Training workstation | Data conversion and Ψ₀ training |

A Jetson Thor is no longer needed. The consoles for the earlier Thor setup are kept: see
[`docs/thor_consoles.md`](docs/thor_consoles.md).

## Repository layout

| Folder | Contents |
|---|---|
| `console/` | **G1 console**: teleop, recording and Ψ₀ deployment from the control PC |
| `GR00T-WholeBodyControl/` | SONIC controller, teleoperation, data recording |
| `Psi0/` | Ψ₀ model, data conversion, training, Ψ₀ policy server |
| `Psi0/third_party/GR00T-WholeBodyControl/` | Policy client used at deployment, `psi_rtc_sonic_client.py` |
| `INSTALL.md` | Installation on the control PC, PC2, the training workstation and the PICO headset |
| `docs/thor_consoles.md` | The older consoles for a Jetson Thor setup |

## Step 0: Install (once)

Follow [`INSTALL.md`](INSTALL.md). It sets up the control PC (CUDA, TensorRT, the SONIC controller and
Python environments, the PICO PC Service, the Ψ₀ environment), the robot's PC2 (Dex1 gripper service and
RealSense camera server), the training workstation (Ψ₀ environment) and the PICO headset. Then start the console on the
control PC and click **Check setup**:

```bash
console/start.sh
```

## Step 1: Teleoperate and record data

On the control PC, start the console with `console/start.sh` and choose **Teleop & record** at the top.
Go through the steps in order: **robot network → Dex1 grippers → camera → PICO service → PICO stream →
controller → recording**.
Recordings are saved on the control PC under `~/sonic_recordings/<session>/`, at 30 Hz.

Details: [`console/README.md`](console/README.md)

## Step 2: Train

All commands run on the training workstation, in `Psi0/`, with the environment from Step 0:

```bash
cd Psi0
source .venv-psi/bin/activate
set -a && source .env && set +a       # HF_TOKEN, WANDB_API_KEY, ...
```

### 2.1 Copy the recordings to the training workstation

Each recording session is one folder in `~/sonic_recordings/` on the control PC (for example
`2026-10-22-17-34-32/`, holding `data/`, `meta/` and `videos/`). Copy it to the training workstation, for
example from the training workstation:

```bash
rsync -a <user>@<control-pc-ip>:~/sonic_recordings/<recording folder> recordings/
```

The console's **Recordings** tab lists the sessions and copies the conversion commands below for the
selected one.

### 2.2 Convert the data

```bash
export task=<dataset name>            # a name you choose, e.g. box_transfer
python scripts/data/raw_sonic_to_psi_lerobot.py --data-root=recordings/<recording folder> \
    --work-dir=data/sonic/lerobot --repo-id=$task --robot-type=g1
python scripts/data/calc_modality_stats.py --task-dir=data/sonic/lerobot/$task
```

This writes `data/sonic/lerobot/$task/` with `meta/stats.json`. Each frame has the camera image, the
robot state (43 numbers: 29 body joints + 2 × 7 gripper joints) and the action (78 numbers: 64 SONIC
motion tokens + 2 × 7 gripper joints).

### 2.3 Download the starting checkpoints (once)

```bash
for d in pre.fast.1by1.2601091803.ckpt.ego200k.he30k postpre.1by1.pad36.2601131206.ckpt.he30k; do
  python scripts/data/download.py --repo-id=USC-PSI-Lab/psi-model --repo-type=model \
      --remote-dir=psi0/$d --local-dir=.cache/checkpoint/$d
done
```

| Folder | What it is | Size |
|---|---|---|
| `pre.fast.1by1.2601091803.ckpt.ego200k.he30k` | Ψ₀ vision-language model (VLM) | ~4.3 GB |
| `postpre.1by1.pad36.2601131206.ckpt.he30k` | Ψ₀ action head | ~2 GB |

### 2.4 Fine-tune

```bash
bash scripts/train/psi0/finetune-real-sonic-psi0-rtc.sh $task
```

The defaults are 1 GPU, batch size 64 and 40,000 steps. The reference run took about 16 hours on one GPU.
To change them, set these variables in front of the command:

| Variable | Default | Meaning |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0` | GPUs to use, e.g. `0,1` |
| `BATCH_SIZE` | `64` | Batch size per GPU |
| `MAX_STEPS` | `40000` | Training steps |
| `TRAIN_IDS` / `VAL_IDS` | `$task` | Training / validation dataset folders |
| `DATA_ROOT` | `data/sonic/lerobot` | Folder that holds the dataset folders |

By default the validation loss is computed on the training data, so it does not measure
generalization. To hold out some episodes, split the dataset first (both parts keep the full-dataset
`meta/stats.json`), then train on the parts. This example uses 2 GPUs:

```bash
python scripts/data/split_lerobot_train_val.py --src data/sonic/lerobot/$task \
    --train data/sonic/lerobot/${task}_train --val data/sonic/lerobot/${task}_val --val-episodes 3,11,17
CUDA_VISIBLE_DEVICES=0,1 TRAIN_IDS=${task}_train VAL_IDS=${task}_val \
    bash scripts/train/psi0/finetune-real-sonic-psi0-rtc.sh $task
```

The second argument names the run: `... finetune-real-sonic-psi0-rtc.sh $task my-run`.

Progress is logged to Weights & Biases (`WANDB_API_KEY` in `.env`); without an account, run
`export WANDB_MODE=offline` first. To check the settings without training, put `DRY_RUN=1` in front
of the command: it prints the full argument list and exits.

### 2.5 Output

The run is written to `.runs/sonic/<run name>.real.flow1000.cosine.lr1.0e-04.b64.gpus1.<timestamp>/`,
with a checkpoint every 5,000 steps (the last five are kept). Step 3 needs this folder.

## Step 3: Deploy

1. Copy the training run directory to the control PC, keeping this layout:
   ```
   <run directory>/
   ├── argv.txt
   ├── run_config.json
   └── checkpoints/ckpt_40000/model.safetensors
   ```
2. On the control PC, start the console with `console/start.sh` and choose **Deploy Psi-0** at the top.
3. Enter the run directory under **Settings > Psi-0 policy server**, then go through the steps in order:
   **robot network → Dex1 grippers → camera → Ψ₀ policy server → controller → Stand up → enter the task
   instruction → Start policy**.

Details: [`console/README.md`](console/README.md).

## Notes

- **Safety:** the robot must hang on the gantry before you start the controller. For an emergency stop, use A+B+X+Y on the PICO or the hardware e-stop. The console's E-stop (F12) is only a backup.
- **Paths:** the G1 console uses the folders inside this repository by default; change them under **Settings > Paths** only if your environments live elsewhere.
- **Deploy with the recording setup:** the controller model, gripper type, camera model and camera mount must be the same at deployment as when the data was recorded.
- **Not included in this repository:** checkpoints, datasets, recordings and virtual environments. Some Git LFS assets the pipeline does not use are also missing: robot meshes (only for visualization and MuJoCo simulation), the Manus glove SDK, H-RDT language embeddings and documentation media. If you need them, clone upstream [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) or [Psi0](https://github.com/physical-superintelligence-lab/Psi0) and run `git lfs pull`.

## Credits and licenses

This repository is based on [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) and [physical-superintelligence-lab/Psi0](https://github.com/physical-superintelligence-lab/Psi0). Each folder keeps its upstream license: see `GR00T-WholeBodyControl/LICENSE`, `GR00T-WholeBodyControl/legal/` and `Psi0/LICENSE`.
