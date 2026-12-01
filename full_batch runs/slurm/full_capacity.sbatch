#!/usr/bin/env bash
# Isolated capacity diagnostics only: outputs cannot enter performance tables.
#SBATCH --job-name=specvlm-full-capacity
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail
umask 077
campaign=${1:?campaign directory}
diagnostic_source=${2:?immutable diagnostic source}
canonical_source=${3:?immutable benchmark source}
shift 3
test -n "${SLURM_JOB_ID:-}" || exit 2
test "${SLURM_CPUS_PER_TASK:?}" -eq 4 || exit 2
module load anaconda/2023.09
unset PYTHONPATH VLM_NUMERICAL_CERTIFICATE VLM_NUMERICAL_CERTIFICATE_DIR VLM_EVIDENCE_ROOT
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export HF_HOME="$campaign/assets/hf"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$diagnostic_source"
{
  date -u --iso-8601=seconds
  hostname
  nvidia-smi
  "$campaign/env/bin/python" -m pip freeze
} > "$campaign/manifests/full-capacity-environment-${SLURM_JOB_ID}.txt"
srun "$campaign/env/bin/python" -u "$diagnostic_source/full_batch runs/tools/diagnose_full_capacity.py" \
  "$campaign" "$canonical_source" "$@" &
step_pid=$!
trap 'kill -TERM "$step_pid" 2>/dev/null || true; wait "$step_pid" || true; exit 143' TERM INT
wait "$step_pid"
