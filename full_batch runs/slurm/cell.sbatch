#!/usr/bin/env bash
# Resource/account/QoS/GRES/time options are supplied by submit_slurm.py after live inspection.
#SBATCH --job-name=specvlm-cell
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail

source_root=${1:?source snapshot directory}
python_bin=${2:?absolute Python executable in validated environment}
dataset_root=${3:?MMSpec dataset directory}
revision=${4:?resolved target checkpoint revision}
method=${5:?method}
batch_size=${6:?requested batch size}
stage=${7:?smoke, testmini, or full}
campaign=${8:?campaign directory}

test -n "${SLURM_JOB_ID:-}" || { echo 'Must run inside Slurm'; exit 2; }
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$campaign/assets/hf}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export VLM_SWEEP_OUTPUT_ROOT="$campaign/results"
mkdir -p "$campaign/manifests"
cd "$source_root"
{
  date -u --iso-8601=seconds
  hostname
  printf 'SLURM_JOB_ID=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$SLURM_JOB_ID" "${CUDA_VISIBLE_DEVICES:-}"
  nvidia-smi
  "$python_bin" -m pip freeze
} > "$campaign/manifests/environment-${SLURM_JOB_ID}.txt"

# Source is an immutable git-archive snapshot; outputs live on the campaign filesystem.
# VLM_SWEEP_OUTPUT_ROOT separates artifacts from the immutable source snapshot.
srun "$python_bin" -u "$source_root/full_batch runs/tools/run_cell.py" \
  --dataset-root "$dataset_root" --revision "$revision" --method "$method" \
  --batch-size "$batch_size" --stage "$stage" \
  --checkpoint-manifest "$campaign/manifests/checkpoints.json" \
  --upstream-root "$campaign/assets/MMSpec" &
step_pid=$!
trap 'kill -TERM "$step_pid" 2>/dev/null || true; wait "$step_pid" || true; exit 143' TERM INT
wait "$step_pid"
