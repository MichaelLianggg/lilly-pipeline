Ψ₀ + SONIC on Unitree G1

End-to-end instructions for recording demonstrations with SONIC teleoperation, converting them to the
Psi-0 (Ψ₀) LeRobot format, fine-tuning Psi-0, and deploying the policy on a real Unitree G1 with Dex1
grippers and a RealSense camera. On the robot side, everything is started from the **G1 console** on the
control PC.

This README covers four stages:

1. Teleoperation and data collection (control PC).
2. Data conversion, statistics and verification (training workstation).
3. Psi-0 fine-tuning and checkpoint selection (training workstation).
4. Real-robot deployment and shutdown (control PC).

> [!WARNING]
> This guide controls a physical robot. Hang the G1 on the gantry before starting the controller, keep the
> workspace clear and people outside the robot's reach, and keep the hardware emergency stop within reach.
> The console's E-STOP (F12) and the PICO's A+B+X+Y are software stops; they do not replace the hardware
> emergency stop. Stop the run if the camera, network, controller or robot state becomes unstable.

## Prerequisites

### Hardware

- Unitree G1 with Dex1 grippers, hanging on a gantry.
- RealSense camera on the robot's head, connected to the robot's PC2.
- PICO 4 / 4 Pro headset with two controllers and two ankle motion trackers.
- Control PC: Linux PC with an RTX 5090, wired to the G1.
- Training workstation: Linux PC with an NVIDIA GPU.

### Software

Install everything once with [INSTALL.md](INSTALL.md):

- Control PC: CUDA, TensorRT, the SONIC controller and models, the SONIC environments `.venv_teleop` and
  `.venv_data_collection`, the XRoboToolkit PC Service, the Psi-0 environment `.venv-psi`, and the robot
  network.
- PC2: the Dex1 gripper service and the camera server.
- Training workstation: the Psi-0 environment `.venv-psi`, `Psi0/.env` and the starting checkpoints.
- PICO headset: the XRoboToolkit app.

Unless stated otherwise, run commands from the repository root, `lilly-pipeline/`.

## Contents

- [0. End-to-End Workflow](#0-end-to-end-workflow)
- [Part I — Teleoperation & Data Collection](#part-i--teleoperation--data-collection)
- [Part II — Prepare the Data for Psi-0](#part-ii--prepare-the-data-for-psi-0)
- [Part III — Fine-Tune Psi-0](#part-iii--fine-tune-psi-0)
- [Part IV — Deploy Psi-0 on the Real G1](#part-iv--deploy-psi-0-on-the-real-g1)
- [Part V — Quick Reference](#part-v--quick-reference)
- [Important Notes](#important-notes)

---

## 0. End-to-End Workflow

![Workflow: record demonstrations on the control PC and clean them, copy the dataset to the training workstation, convert it, fine-tune Psi-0, copy the trained model back to the control PC, and deploy it on the G1](docs/workflow.svg)

---

## Part I — Teleoperation & Data Collection

All steps in Part I run on the control PC.

### 1. Start the G1 Robot

1. Hang the G1 on the gantry.

2. Press the power button briefly, then press and hold it for at least 2 seconds.

3. Wait about 1 minute until the robot has booted. It is then in the zero-torque state: the joints move
   freely by hand.

---

### 2. Open the G1 Console

```bash
console/start.sh
```

Click **Teleop & record** at the top. Steps 3–9 are the console's rows, from top to bottom.

The first time, click **Check setup** (top right): it lists anything still missing, with the command that
fixes it.

---

### 3. Robot Network

Plug in the robot cable. Wait until the **Robot network** row turns green (the robot answers ping).

If the row says the interface has no IP address, click **Configure interface**.

---

### 4. Dex1 Grippers (on PC2)

Click **Start service**. The first time in a console session, enter the PC2 password.

---

### 5. Camera (on PC2)

Click **Start**. Check the image in the **Camera preview** tab (**Start preview**).

---

### 6. PICO Service

Click **Start**. On the headset, open XRoboToolkit and, next to **PC Service**, enter the address shown
after **This PC** at the top of the console. Wait until the status shows **WORKING**.

---

### 7. PICO Stream

Click **Start**.

---

### 8. Controller

Click **Start**. The robot moves to its default pose. Wait until the row shows:

```text
Ready (default pose): press A+B+X+Y on the PICO to start teleoperation
```

---

### 9. Recording

Enter the **Task prompt**: the instruction Psi-0 will learn. Use the same text at deployment. Then click
**Start** and wait until the row shows:

```text
Ready: Left Grip + A on the PICO, or Start episode
```

---

### 10. Teleoperation Checklist

**Robot (PC2)**

- [ ] Dex1 gripper service running.
- [ ] Camera running; the image shows in **Camera preview**.

**Control PC (console)**

- [ ] Robot network: green.
- [ ] PICO service: the headset shows **WORKING**.
- [ ] PICO stream running.
- [ ] Controller: `Ready (default pose)`.
- [ ] Recording: `Ready`, with the right task prompt.

---

### 11. Start Teleoperation

1. Lower the robot until it stands on its feet with the gantry rope slack (still attached). Once the
   policy starts, it balances the robot.

2. Stand in the calibration pose: upright, looking straight ahead, feet together, upper arms at your
   sides, forearms bent 90° forward, palms facing inward.

3. Press:

```text
A + B + X + Y
```

Hold the calibration pose for 1–2 seconds. The policy engages and calibrates (PLANNER mode).

4. Align your arms with the robot's current pose, then press:

```text
A + X
```

The robot follows your whole body (POSE mode).

#### PICO Controller Shortcuts

| Action | Buttons | Notes |
|---|---|---|
| **Start / Stop policy** | **A+B+X+Y** | First press: engage + calibrate. Again: emergency stop → OFF. |
| **Toggle POSE** | **A+X** | Switches between PLANNER ↔ POSE (whole-body teleoperation). |
| **Toggle PLANNER_FROZEN_UPPER** | **B+Y** | Switches between POSE ↔ PLANNER_FROZEN_UPPER (walk with the upper body frozen). |
| **Start / Stop episode** | **Left Grip + A** | Same as **● Start episode** in the console. |
| **Discard episode** | **Left Grip + B** | Same as **Discard episode** in the console. |

---

### 12. Record Episodes

Start / stop and save an episode:

```text
Left Grip + A
```

Discard the episode being recorded:

```text
Left Grip + B
```

Repeat the task for as many successful episodes as needed. The recordings are saved at 30 Hz in:

```text
~/sonic_recordings/<session>/
```

Each start of the **Recording** row creates a new session, named after its start time (for example
`2026-10-22-17-34-32`).

---

### 13. Stop Teleoperation

1. Press **A+B+X+Y** on the PICO. The policy stops (OFF) and the robot goes limp in the gantry.

2. Click **Stop all** in the console. It stops everything on the control PC, the controller first.

3. Click **Stop service** in the **Dex1 grippers** row and **Stop** in the **Camera** row. These run on PC2
   and keep running after **Stop all**.

---

### 14. Clean and Merge the Sessions

Discarded episodes are still saved on disk, only flagged. This step removes them, removes stale frames
(teleoperation pauses, dropped frames) and merges the sessions into one dataset. Run it even for a single
session. The source sessions are not changed.

```bash
cd GR00T-WholeBodyControl
source .venv_data_collection/bin/activate
export task=box_transfer        # dataset name you choose; use the same name in Parts II and III
python gear_sonic/scripts/process_dataset.py \
  --dataset-path \
    ~/sonic_recordings/<session-1> \
    ~/sonic_recordings/<session-2> \
  --output-path ~/sonic_datasets/$task
deactivate
cd ..
```

The merged dataset is written to:

```text
~/sonic_datasets/$task/
```

If you teleoperated in VR_3PT mode, add `--no-remove-stale-smpl`; otherwise every frame is removed.

---

## Part II — Prepare the Data for Psi-0

All steps in Parts II and III run on the training workstation.

### 15. Set Up the Shell

```bash
cd Psi0
source .venv-psi/bin/activate
set -a && source .env && set +a      # HF_TOKEN, W&B settings
export task=box_transfer             # the dataset name from step 14
```

Use this shell for steps 16–22.

---

### 16. Copy the Dataset from the Control PC

```bash
rsync -a <user>@<control-pc-ip>:~/sonic_datasets/$task recordings/
```

The dataset is now in `Psi0/recordings/$task/`.

---

### 17. Convert to the Psi-0 Format

```bash
python scripts/data/raw_sonic_to_psi_lerobot.py \
  --data-root=recordings/$task \
  --work-dir=data/sonic/lerobot \
  --repo-id=$task \
  --robot-type=g1
```

The converted dataset is written to:

```text
Psi0/data/sonic/lerobot/$task/
```

---

### 18. Calculate the Dataset Statistics

```bash
python scripts/data/calc_modality_stats.py --task-dir=data/sonic/lerobot/$task
```

This writes `meta/stats.json`, which training needs.

---

### 19. Verify the Dataset

```bash
DATASET=data/sonic/lerobot/$task
jq '{total_episodes, total_frames, fps}' $DATASET/meta/info.json
jq -s 'map(.instruction) | unique' $DATASET/meta/episodes.jsonl
ls -lh $DATASET/meta/stats.json
```

Check that `total_episodes` is the number of episodes you kept, `fps` is `30`, and the instruction list
shows only your task prompt.

---

## Part III — Fine-Tune Psi-0

### 20. Fine-Tune Psi-0

```bash
bash scripts/train/psi0/finetune-real-sonic-psi0-rtc.sh $task <experiment name>
```

Arguments:

```text
1st argument: dataset folder name ($task)
2nd argument: experiment name, used in the run folder name (optional; default: the dataset name)
```

Without a Weights & Biases account, run `export WANDB_MODE=offline` first.

The defaults are 1 GPU, batch size 64 and 40,000 steps. To change them, set these variables in front of
the command, for example `CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=32 bash scripts/train/...`:

| Variable | Default | Meaning |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0` | GPUs to use, e.g. `0,1` |
| `BATCH_SIZE` | `64` | Batch size per GPU; if the GPU runs out of memory, try `32`, `16` or `8` |
| `MAX_STEPS` | `40000` | Training steps |
| `TRAIN_IDS` / `VAL_IDS` | `$task` | Training / validation dataset folders |
| `DRY_RUN` | not set | `1`: print the training arguments and exit |

#### Optional — Hold Out Validation Episodes

By default the validation set is the training set. To measure the validation loss on unseen episodes,
split the dataset first, then train on the two parts:

```bash
python scripts/data/split_lerobot_train_val.py --src data/sonic/lerobot/$task \
  --train data/sonic/lerobot/${task}_train --val data/sonic/lerobot/${task}_val --val-episodes 3,11,17
TRAIN_IDS=${task}_train VAL_IDS=${task}_val \
  bash scripts/train/psi0/finetune-real-sonic-psi0-rtc.sh $task
```

---

### 21. Monitor Training and Select a Checkpoint

The training log prints the run folder as:

```text
Accelerator runs in: .runs/sonic/<run>
```

Monitor the training and validation loss in the terminal or in W&B. A checkpoint is saved every 5,000
steps in `Psi0/.runs/sonic/<run>/checkpoints/ckpt_<step>/` (the last five are kept). Select a checkpoint
with a good validation loss rather than assuming the last one is the best, and record both:

```text
RUN=<run>
STEP=<selected step>
```

You will use them in deployment.

---

## Part IV — Deploy Psi-0 on the Real G1

### 22. Copy the Model to the Control PC

On the training workstation, in the shell from step 15:

```bash
RUN=<run>
STEP=<selected step>
rsync -aR .runs/sonic/./$RUN/{argv.txt,run_config.json,checkpoints/ckpt_$STEP/model.safetensors} \
  <user>@<control-pc-ip>:~/psi0_runs/
```

This copies only the files deployment needs. On the control PC:

```text
~/psi0_runs/<run>/
├── argv.txt
├── run_config.json
└── checkpoints/ckpt_<step>/model.safetensors
```

All remaining steps run on the control PC.

---

### 23. Start the G1 Robot

As in [step 1](#1-start-the-g1-robot).

---

### 24. Open the Console for Deployment

```bash
console/start.sh
```

Click **Deploy Psi-0** at the top. Under **Settings > Psi-0 policy server**, set:

- **Checkpoint run directory**: `~/psi0_runs/<run>`
- **Checkpoint step**: the selected step

Then click **Save settings**.

---

### 25. Robot Network, Dex1 Grippers, Camera

As in [steps 3–5](#3-robot-network).

---

### 26. Psi-0 Policy Server

Click **Start**. Loading the model takes about a minute. Wait until the row shows:

```text
Ready, waiting for the policy client
```

---

### 27. Controller

Click **Start**. The robot moves to its default pose. Wait until the row shows:

```text
Ready (default pose): click Stand up
```

---

### 28. Enter the Instruction and Stand Up

1. In the **Policy** row, enter the **Instruction**: the task prompt exactly as recorded in step 9.

2. Lower the robot until its feet are flat, keeping the gantry slightly taut.

3. Click **Stand up** in the **Controller** row. The robot leaves its default pose and the planner keeps it
   standing; the policy does not run yet. Wait until the **Policy** row shows:

```text
Standing: the planner holds the robot; click ▶ Start policy
```

---

### 29. Deployment Checklist

Before starting the policy, verify:

**Robot (PC2)**

- [ ] Dex1 gripper service running.
- [ ] Camera running.

**Control PC (console)**

- [ ] Psi-0 policy server: `Ready`.
- [ ] Controller: `In control`.
- [ ] Policy: `Standing`, with the right instruction.

**Safety**

- [ ] The robot hangs on the gantry, nobody is near it, and someone is ready at F12 or the hardware
      emergency stop.

---

### 30. Start the Policy

Click **▶ Start policy**. From the next action, the robot follows Psi-0, and the **Policy** row shows:

```text
● Psi-0 policy is driving the robot
```

---

### 31. Stop Deployment

#### Pause

Click **Hold (F9)**. The planner keeps the robot standing and the policy's actions are ignored. Click
**▶ Resume policy** to continue.

#### Normal Stop

1. Click **Hold (F9)**.

2. Make sure the gantry holds the robot.

3. Click **Stop policy**. The controller damps the motors and exits; the robot goes limp.

4. Click **Stop all**, then stop the **Camera** and **Dex1 grippers** rows (they run on PC2).

#### Emergency Stop

Press **F12** (**E-STOP** in the console) or the hardware emergency stop. The robot goes into damping
(limp).

---

## Part V — Quick Reference

### Teleoperation / Data Collection Processes

| Machine | Console row | Process |
|---|---|---|
| PC2 | Dex1 grippers | `dex1_1_gripper_server --network eth0` (sudo) |
| PC2 | Camera | SONIC composed camera server (RealSense), port 5555 |
| Control PC | PICO service | XRoboToolkit PC Service |
| Control PC | PICO stream | SONIC PICO streamer → controller, port 5556 |
| Control PC | Controller | SONIC controller: `deploy.sh --input-type zmq_manager --hand-type dex1` |
| Control PC | Recording | SONIC data exporter → `~/sonic_recordings/` |

### Psi-0 Deployment Processes

| Machine | Console row | Process |
|---|---|---|
| PC2 | Dex1 grippers | `dex1_1_gripper_server --network eth0` (sudo) |
| PC2 | Camera | SONIC composed camera server (RealSense), port 5555 |
| Control PC | Psi-0 policy server | `Psi0/src/psi/deploy/serve_psi0_sonic.py`, port 8014 |
| Control PC | Controller | SONIC controller: `deploy.sh --input-type zmq_manager --hand-type dex1` |
| Control PC | Policy | Psi-0 policy client `psi_rtc_sonic_client.py` → controller, port 5556 |

### Data Flow

```text
~/sonic_recordings/<session>/              control PC (step 12)
    ↓ process_dataset.py                   step 14
~/sonic_datasets/$task/
    ↓ rsync                                step 16
Psi0/recordings/$task/                     training workstation
    ↓ raw_sonic_to_psi_lerobot.py          step 17
Psi0/data/sonic/lerobot/$task/
    ↓ calc_modality_stats.py               step 18
meta/stats.json
    ↓ finetune-real-sonic-psi0-rtc.sh      step 20
Psi0/.runs/sonic/<run>/checkpoints/ckpt_<step>/
    ↓ rsync                                step 22
~/psi0_runs/<run>/                         control PC → Psi-0 policy server
```

### Command Line

`console/g1ctl.py` does everything the console does, with the same settings:

```bash
python3 console/g1ctl.py check       # setup status
python3 console/g1ctl.py status
python3 console/g1ctl.py estop
python3 console/g1ctl.py stop-all
tmux attach -t g1                    # watch the processes
```

Logs are in `~/.g1_console/logs/` on the control PC.

---

## Important Notes

- Record and deploy with the same controller model, grippers, camera, and camera mount and pitch.
- Keep the recording rate at 30 Hz (**Settings > Recording**); the conversion refuses other rates.
- Teleoperation and deployment cannot run at the same time: both drive the controller on port 5556.

Based on [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) and
[physical-superintelligence-lab/Psi0](https://github.com/physical-superintelligence-lab/Psi0); each folder
keeps its upstream license.
