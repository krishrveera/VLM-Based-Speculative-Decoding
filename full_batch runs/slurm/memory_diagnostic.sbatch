#!/usr/bin/env bash
# Extra host RAM for observer copies, with the original four-CPU inference step.
#SBATCH --job-name=specvlm-memory-diagnostic
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail
umask 077
campaign=${1:?campaign directory}
source_root=${2:?immutable canonical diagnostic source}
shift 2
test -n "${SLURM_JOB_ID:-}" || exit 2
test "${SLURM_CPUS_PER_TASK:?}" -ge 4 || exit 2
module load anaconda/2023.09
unset PYTHONPATH VLM_NUMERICAL_CERTIFICATE VLM_NUMERICAL_CERTIFICATE_DIR VLM_EVIDENCE_ROOT
export HF_HOME="$campaign/assets/hf"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MMSPEC_UPSTREAM_ROOT="$campaign/assets/MMSpec"
cd "$source_root"
{
  date -u --iso-8601=seconds
  hostname
  printf 'JOB_CPUS_PER_TASK=%s\nDIAGNOSTIC_STEP_CPUS=4\n' "$SLURM_CPUS_PER_TASK"
  printf 'PYTORCH_CUDA_ALLOC_CONF=%s\nPYTORCH_ALLOC_CONF=%s\n' "${PYTORCH_CUDA_ALLOC_CONF:-}" "${PYTORCH_ALLOC_CONF:-}"
  nvidia-smi
  "$campaign/env/bin/python" -m pip freeze
} > "$campaign/manifests/memory-diagnostic-environment-${SLURM_JOB_ID}.txt"
srun --cpus-per-task=4 "$campaign/env/bin/python" -u "$source_root/full_batch runs/tools/diagnose_methods.py" \
  "$campaign" "$source_root" "$@" &
step_pid=$!
trap 'kill -TERM "$step_pid" 2>/dev/null || true; wait "$step_pid" || true; exit 143' TERM INT
wait "$step_pid"
