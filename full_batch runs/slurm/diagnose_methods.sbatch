#!/usr/bin/env bash
# Supply inspected account/QoS/GRES/wall time at submission; exactly one GPU.
# Full smoke witness: --smoke-cohorts --dtype float32 --max-new-tokens 1024
#SBATCH --job-name=specvlm-method-diagnostic
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail
umask 077
campaign=${1:?campaign directory}
source_root=${2:?immutable source snapshot directory}
shift 2
test -n "${SLURM_JOB_ID:-}" || { echo 'Must run inside Slurm'; exit 2; }
module load anaconda/2023.09
unset PYTHONPATH
export HF_HOME="$campaign/assets/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MMSPEC_UPSTREAM_ROOT="$campaign/assets/MMSpec"
cd "$source_root"
srun "$campaign/env/bin/python" -u "$source_root/full_batch runs/tools/diagnose_methods.py" \
  "$campaign" "$source_root" "$@" &
step_pid=$!
trap 'kill -TERM "$step_pid" 2>/dev/null || true; wait "$step_pid" || true; exit 143' TERM INT
wait "$step_pid"
