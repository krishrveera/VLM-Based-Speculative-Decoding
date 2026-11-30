#!/usr/bin/env bash
# Resource/account/QoS/GRES/time flags are supplied after live inspection.
#SBATCH --job-name=specvlm-pilot
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail
umask 077
campaign=${1:?campaign directory}
source_root=${2:?immutable source snapshot directory}
shift 2
test -n "${SLURM_JOB_ID:-}" || { echo 'Must run inside Slurm'; exit 2; }
module load anaconda/2023.09
unset PYTHONPATH
export PYTHONUNBUFFERED=1
export HF_HOME="$campaign/assets/hf"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export VLM_SWEEP_OUTPUT_ROOT="$campaign/results"
export MMSPEC_UPSTREAM_ROOT="$campaign/assets/MMSpec"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p "$campaign/manifests" "$campaign/logs" "$campaign/results"
python_bin="$campaign/env/bin/python"
cd "$source_root"
{
  date -u --iso-8601=seconds
  hostname
  printf 'SLURM_JOB_ID=%s\nCUDA_VISIBLE_DEVICES=%s\n' "$SLURM_JOB_ID" "${CUDA_VISIBLE_DEVICES:-}"
  nvidia-smi
  "$python_bin" -m pip freeze
} > "$campaign/manifests/pilot-environment-${SLURM_JOB_ID}.txt"
srun "$python_bin" -u "$source_root/full_batch runs/tools/pilot.py" \
  "$campaign" "$source_root" --python "$python_bin" "$@" &
step_pid=$!
trap 'kill -TERM "$step_pid" 2>/dev/null || true; wait "$step_pid" || true; exit 143' TERM INT
wait "$step_pid"
