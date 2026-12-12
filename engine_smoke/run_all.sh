#!/bin/bash
# Run every engine/config pair in its own process. Finished configs are skipped,
# so the script can simply be rerun after a spot preemption.
export HF_HOME=/mnt/old/home/krishrveera/.cache/huggingface
export PATH=$HOME/.local/bin:$PATH
S=$HOME/smoke
mkdir -p $S/results $S/logs
# SGLang JIT-compiles kernels: needs g++ plus a CUDA 13 nvcc/cudart matching torch cu130.
# The pip cu13 toolkit provides both (lib64 and libcudart.so symlinks added by setup).
C13=$HOME/venv-sgl/lib/python3.12/site-packages/nvidia/cu13

run() {  # engine venv config
  local out=$S/results/$1_$3.json
  [ -f "$out" ] && { echo "$1 $3 skipped (done)" >> $S/status.txt; return; }
  echo "$(date -u +%H:%M:%S) $1 $3 start" >> $S/status.txt
  # venv bin on PATH: SGLang/FlashInfer JIT builds call the venv's ninja
  local path=$HOME/$2/bin:$PATH cuda_home=${CUDA_HOME:-}
  if [ "$2" = venv-sgl ]; then path=$HOME/$2/bin:$C13/bin:$PATH; cuda_home=$C13; fi
  PATH=$path CUDA_HOME=$cuda_home timeout 1500 $HOME/$2/bin/python $S/run_$1.py --config $3 \
    --prompts $S/prompts.json --out $out > $S/logs/$1_$3.log 2>&1
  echo "$(date -u +%H:%M:%S) $1 $3 exit=$?" >> $S/status.txt
  pkill -f "sglang" 2>/dev/null; pkill -f "vllm" 2>/dev/null; sleep 5
}

for c in greedy eagle3 ngram suffix eagle1; do run vllm venv-vllm $c; done
for c in greedy eagle3 eagle3_tree ngram eagle1; do run sgl venv-sgl $c; done
echo "ALL_DONE $(date -u +%H:%M:%S)" >> $S/status.txt
