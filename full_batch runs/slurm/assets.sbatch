#!/usr/bin/env bash
# CPU-only checkpoint staging; inference runs in separate one-GPU jobs.
#SBATCH --job-name=specvlm-assets
#SBATCH --ntasks=1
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
cd "$source_root"
df -h "$campaign"
srun "$campaign/env/bin/python" -u "$source_root/full_batch runs/tools/stage_assets.py" \
  "$campaign" --methods "$@"
