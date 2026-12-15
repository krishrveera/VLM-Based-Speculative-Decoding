#!/bin/bash
# One-time setup on a VM restored from the engine-env snapshot (boot) and the
# old data snapshot (second disk): mount the data disk, build workloads, fetch drafts.
set -e
export HF_HOME=/mnt/old/home/krishrveera/.cache/huggingface
[ -d "$HOME/venv-vllm" ] && [ -d "$HOME/venv-sgl" ] || { echo "WRONG_ROOT: engine venvs missing"; exit 1; }

# the data disk is a copy of an old boot disk: give its root partition a distinct
# label so the next boot cannot pick it as / by mistake, then mount it
DEV=$(lsblk -rno NAME,LABEL,MOUNTPOINT | awk '$2=="cloudimg-rootfs" && $3=="" {print "/dev/"$1; exit}')
if [ -n "$DEV" ]; then sudo e2label "$DEV" vlmspec-old; sudo udevadm trigger; sudo udevadm settle; fi
DEV=$(sudo blkid -L vlmspec-old)
sudo mkdir -p /mnt/old
mountpoint -q /mnt/old || sudo mount "$DEV" /mnt/old
sudo chown -R "$(id -u):$(id -g)" /mnt/old/home/krishrveera/.cache /mnt/old/home/krishrveera/MMSpec

mkdir -p ~/bench/code ~/bench/workloads ~/bench/results ~/bench/logs
cp ~/bench_code/*.py ~/bench/code/

# workloads at every resolution setting from the MMSpec test split
~/venv-vllm/bin/python ~/bench/code/prep_workload.py \
  /mnt/old/home/krishrveera/MMSpec/dataset/MMSpec/test ~/bench/workloads default low high xhigh

# draft models not in the old cache
~/venv-vllm/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["Rayzl/qwen2.5-vl-7b-eagle3-sgl", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"]:
    print(repo, snapshot_download(repo))
EOF

# environment record for the paper (versions, GPU, driver)
{ nvidia-smi; ~/venv-vllm/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)";
  ~/venv-sgl/bin/python -c "import sglang, torch, transformers; print('sglang', sglang.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"; } > ~/bench/environment.txt 2>&1
echo SETUP_OK
