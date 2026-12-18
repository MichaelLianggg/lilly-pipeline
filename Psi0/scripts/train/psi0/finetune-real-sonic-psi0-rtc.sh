#!/bin/bash
#
# Fine-tune Psi-0 on G1 + SONIC + Dex1 recordings, with training-time RTC, for deployment on Jetson Thor.
#
# Data: the output of scripts/data/raw_sonic_to_psi_lerobot.py (columns `states` 43, `action` 78 =
# 64 SONIC motion tokens + 14 Dex1 hand joints, `task`, video observation.images.egocentric) with
# meta/stats.json from scripts/data/calc_modality_stats.py.
#
# Starting point: the Psi-0 baseline from USC-PSI-Lab/psi-model
#   VLM          psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k   (frozen here)
#   action head  psi0/postpre.1by1.pad36.2601131206.ckpt.he30k
# The action head was post-trained with 36-dim actions, so only its transformer blocks are
# loaded; the action input/output layers start fresh. The log says so
# ("action header size mismatch, only loaded transformer blocks"); that is expected.
#
# --model.rtc --model.max-delay=8 (training-time RTC) is what makes the checkpoint usable on Thor:
# the policy server then continues the running chunk in one forward pass (~0.12 s on Thor).
# A checkpoint trained with --model.no-rtc is served with test-time RTC guidance, which is about
# 3x slower and too slow for Thor.
#
# Usage: bash scripts/train/psi0/finetune-real-sonic-psi0-rtc.sh <dataset> [exp]
#   <dataset>  dataset folder name under DATA_ROOT
#   [exp]      experiment name, used in the run directory name (default: <dataset>)
#
# Environment overrides (defaults in brackets):
#   CUDA_VISIBLE_DEVICES   GPUs to use [0]
#   DATA_ROOT              folder containing the dataset folders [data/sonic/lerobot]
#   TRAIN_IDS / VAL_IDS    training / validation dataset folders [<dataset>]
#   VLM_DIR                [.cache/checkpoint/pre.fast.1by1.2601091803.ckpt.ego200k.he30k]
#   HEADER_DIR             [.cache/checkpoint/postpre.1by1.pad36.2601131206.ckpt.he30k]
#   BATCH_SIZE             per-GPU batch size [64]
#   MAX_STEPS              training steps [40000]
#   MASTER_PORT            torchrun port [29511]

set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <dataset> [exp]"
    echo "Example: $0 box_transfer_psi0 box-transfer"
    exit 1
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
source "${PSI_VENV:-.venv-psi}/bin/activate"

task="$1"
exp="${2:-$task}"
DATA_ROOT=${DATA_ROOT:-data/sonic/lerobot}
TRAIN_IDS=${TRAIN_IDS:-$task}
VAL_IDS=${VAL_IDS:-$task}
VLM_DIR=${VLM_DIR:-.cache/checkpoint/pre.fast.1by1.2601091803.ckpt.ego200k.he30k}
HEADER_DIR=${HEADER_DIR:-.cache/checkpoint/postpre.1by1.pad36.2601131206.ckpt.he30k}
BATCH_SIZE=${BATCH_SIZE:-64}
MAX_STEPS=${MAX_STEPS:-40000}
MASTER_PORT=${MASTER_PORT:-29511}
NPROC_PER_NODE=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

for f in "$VLM_DIR/model.safetensors" "$HEADER_DIR/action_header.safetensors"; do
    [ -s "$f" ] || { echo "FATAL: $f not found. Download the starting checkpoints first (see README)." >&2; exit 1; }
done
for d in $TRAIN_IDS $VAL_IDS; do
    [ -s "$DATA_ROOT/$d/meta/stats.json" ] \
        || { echo "FATAL: $DATA_ROOT/$d/meta/stats.json not found. Convert the data and compute statistics first." >&2; exit 1; }
done

ulimit -n 65535
echo "Dataset: $TRAIN_IDS (val: $VAL_IDS) in $DATA_ROOT | exp: $exp | $NPROC_PER_NODE GPU(s), batch $BATCH_SIZE per GPU"

args="
finetune_real_psi0_config \
--seed=292285 \
--exp=$exp \
--train.name=sonic \
--train.data_parallel=ddp \
--train.mixed_precision=bf16 \
--train.train_batch_size=$BATCH_SIZE \
--train.max_checkpoints_to_keep=5 \
--train.gradient_accumulation_steps=1 \
--train.learning_rate=1e-4 \
--train.max_training_steps=$MAX_STEPS \
--train.warmup_ratio=None \
--train.warmup_steps=1000 \
--train.checkpointing_steps=5000 \
--train.validation_steps=1000 \
--train.val_num_batches=20 \
--train.num_workers=32 \
--train.max_grad_norm=1.0 \
--train.lr_scheduler_type=cosine \
--train.lr_scheduler_kwargs.weight_decay=1e-6 \
--train.lr_scheduler_kwargs.betas 0.95 0.999 \
--log.report_to=wandb \
--data.root_dir=$DATA_ROOT \
--data.train_repo_ids $TRAIN_IDS \
--data.val_repo_ids $VAL_IDS \
--data.transform.field.stat-path=meta/stats.json \
--data.transform.field.stat-action-key=action \
--data.transform.field.stat-state-key=states \
--data.transform.field.action_norm_type=bounds \
--data.transform.field.no-use-norm-mask \
--data.transform.field.normalize-state \
--data.transform.model.img-aug \
--data.transform.model.resize.size 240 320 \
--data.transform.model.center_crop.size 240 320 \
--model.model_name_or_path=$VLM_DIR \
--model.pretrained-action-header-path=$HEADER_DIR \
--model.noise-scheduler=flow \
--model.train-diffusion-steps=1000 \
--model.n_conditions=0 \
--model.action-chunk-size=30 \
--model.action-dim=78 \
--model.action-exec-horizon=30 \
--model.observation-horizon=1 \
--model.odim=43 \
--model.view_feature_dim=2048 \
--model.no-tune-vlm \
--model.no-use_film \
--model.no-combined_temb \
--model.rtc \
--model.max-delay=8
"

if [ -n "${DRY_RUN:-}" ]; then
    printf '%s\n' $args
    echo "DRY_RUN set - not launching torchrun"
    exit 0
fi

torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$MASTER_PORT scripts/train.py $args
