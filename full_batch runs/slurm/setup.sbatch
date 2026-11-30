#!/usr/bin/env bash
# Submit with inspected account/QoS and exactly one GPU. No setup on login node.
#SBATCH --job-name=specvlm-setup
#SBATCH --ntasks=1
set -Eeuo pipefail
campaign=${1:?campaign directory}
source_root=${2:?immutable source snapshot}
test -n "${SLURM_JOB_ID:-}" || exit 2
module load anaconda/2023.09
unset PYTHONPATH
export HF_HOME="$campaign/assets/hf"
export PIP_CACHE_DIR="$campaign/assets/pip"
export TMPDIR="$campaign/tmp"
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "$campaign/manifests"
nvidia-smi
if [ ! -x "$campaign/env/bin/python" ]; then
  python -m venv "$campaign/env"
fi
py="$campaign/env/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install -r "$source_root/full_batch runs/requirements.txt"
"$py" -c 'import torch,transformers; from transformers import Qwen2_5_VLForConditionalGeneration; print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
"$py" -m pip freeze > "$campaign/manifests/pip-freeze.txt"
upstream="$campaign/assets/MMSpec"
if [ ! -d "$upstream/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/killthefullmoon/MMSpec.git "$upstream"
fi
git -C "$upstream" checkout 290486861eabd746075ca776adb66175636c1fc0
MMSPEC_UPSTREAM_ROOT="$upstream" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -m pytest "$source_root/full_batch runs/tests" -q \
  --junitxml="$campaign/manifests/setup-tests.xml"
"$py" "$source_root/full_batch runs/tools/audit_upstream.py" "$upstream" \
  --out "$campaign/manifests/upstream-audit.json"
"$py" "$source_root/full_batch runs/tools/stage_assets.py" "$campaign" --methods target vispec eagle eagle2 eagle3 medusa msd
"$py" "$source_root/full_batch runs/tools/preflight_gpu.py" "$campaign" "$source_root"
printf 'SETUP_READY\n'
