#!/usr/bin/env bash
# Diagnostic reference only. Submit one A6000 and enough host RAM for backing weights.
# A job may reserve extra CPUs to meet memory policy; the actual step uses four.
#SBATCH --job-name=specvlm-offload-reference
#SBATCH --ntasks=1
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail
umask 077
campaign=${1:?campaign directory}
reference_source=${2:?immutable offload driver snapshot}
canonical_source=${3:?immutable benchmark engine snapshot}
shift 3
test -n "${SLURM_JOB_ID:-}" || { echo 'Must run inside Slurm'; exit 2; }
test "${SLURM_CPUS_PER_TASK:?allocated CPU count}" -ge 4 || exit 2
module load anaconda/2023.09
unset PYTHONPATH
unset VLM_NUMERICAL_CERTIFICATE VLM_NUMERICAL_CERTIFICATE_DIR VLM_EVIDENCE_ROOT
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export HF_HOME="$campaign/assets/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MMSPEC_UPSTREAM_ROOT="$campaign/assets/MMSpec"
cd "$reference_source"
{
  date -u --iso-8601=seconds
  hostname
  printf 'JOB_CPUS_PER_TASK=%s\nREFERENCE_STEP_CPUS=4\n' "$SLURM_CPUS_PER_TASK"
  nvidia-smi
  "$campaign/env/bin/python" -m pip freeze
} > "$campaign/manifests/offload-environment-${SLURM_JOB_ID}.txt"
srun --cpus-per-task=4 "$campaign/env/bin/python" -u \
  "$reference_source/full_batch runs/tools/diagnose_offload.py" \
  "$campaign" "$canonical_source" "$@" &
step_pid=$!
trap 'kill -TERM "$step_pid" 2>/dev/null || true; wait "$step_pid" || true; exit 143' TERM INT
wait "$step_pid"
