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

All commands run on the GPU server, in `Psi0/`, with the environment from Step 0:

```bash
cd Psi0
source .venv-psi/bin/activate
set -a && source .env && set +a       # HF_TOKEN, WANDB_API_KEY, ...
```

### 2.1 Copy the recordings to the server

Each recording session on Thor is one folder in `~/sonic_recordings/` (for example
`2026-10-22-17-34-32/`, holding `data/`, `meta/` and `videos/`). Copy it to the server, for example:

```bash
rsync -a <user>@<thor-ip>:~/sonic_recordings/<recording folder> recordings/
```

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

### Why this recipe

This recipe trains with **RTC** (real-time chunking, `--model.rtc --model.max-delay=8`). Thor needs it.

The policy plans the next second of motion while the robot is still moving. When the plan arrives,
it must continue smoothly from the actions the robot executed while the plan was being computed.

- **Trained with RTC:** the model learned to continue from those actions. On Thor, one plan takes
  about 0.12 s (measured offline), well under the 0.5 s budget.
- **Trained without RTC:** the deploy server forces the continuation at run time. This makes each plan
  about 3× slower (0.3 to 0.5 s offline, over 2 s on the robot). On Thor the robot stalls, and the
  policy server crashes once a plan takes longer than one second.

The other recipes in `scripts/train/psi0/`, including `finetune-real-sonic-psi0-2.8B-sonic1.1-robust.sh`,
turn RTC off (`--model.no-rtc`). They also expect different data columns. Do not use them for a model
you will deploy on Thor.

More about the training options: [`Psi0/examples/psi0_for_sonic.md`](Psi0/examples/psi0_for_sonic.md)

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
