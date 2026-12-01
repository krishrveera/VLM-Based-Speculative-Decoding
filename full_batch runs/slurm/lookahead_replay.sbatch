#!/usr/bin/env bash
# CPU-only analysis of saved outputs; never changes the measured runtime.
# Supply inspected account/partition/QoS at submission. Retries replay all data.
#SBATCH --job-name=specvlm-lookahead-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@90
set -Eeuo pipefail
umask 077
campaign=${1:?campaign directory}
analysis_source=${2:?committed analysis snapshot}
python=${3:?campaign Python}
cell=${4:?saved production cell}
plan_sha=${5:?expected producer plan SHA256}
interpreter_target=${6:?expected resolved interpreter target}
interpreter_sha=${7:?expected interpreter SHA256}
shift 7
test -n "${SLURM_JOB_ID:-}" || { echo 'Must run inside Slurm'; exit 2; }
module load anaconda/2023.09
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=""
export HF_HOME="$campaign/assets/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
cd "$analysis_source"
"$python" - "$cell/plan.json" "$plan_sha" "$python" "$interpreter_target" "$interpreter_sha" <<'PY'
import hashlib, json, sys
from pathlib import Path
interpreter = Path(sys.argv[3]).resolve(strict=True)
if str(interpreter) != sys.argv[4] or hashlib.sha256(interpreter.read_bytes()).hexdigest() != sys.argv[5]:
    raise SystemExit('Virtual environment interpreter target changed after audit submission')
path = Path(sys.argv[1])
if hashlib.sha256(path.read_bytes()).hexdigest() != sys.argv[2]:
    raise SystemExit('Producer plan changed after audit submission')
if json.loads((path.parent / 'status.json').read_text())['status'] != 'completed':
    raise SystemExit('Producer cell has not completed; ancestry analysis cannot approve it')
PY
srun "$python" -u "$analysis_source/full_batch runs/tools/lookahead_full_replay.py" \
  --evidence-root "$campaign" --cell-directory "$cell" "$@" &
worker_pid=$!
trap 'kill -TERM "$worker_pid" 2>/dev/null || true; wait "$worker_pid" || true; exit 143' TERM INT
wait "$worker_pid"
