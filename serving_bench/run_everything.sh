#!/bin/bash
# Full benchmark on one GPU, in priority order. Every stage is resumable, so after a
# spot preemption simply rerun this script.
cd "$HOME/bench"
PY=$HOME/venv-vllm/bin/python
$PY code/run_matrix.py --root "$HOME/bench" --only A   # baseline Q1 + reference history
$PY code/run_matrix.py --root "$HOME/bench" --only B   # Q1 core sweep, every method
$PY code/run_matrix.py --root "$HOME/bench" --only C   # Q2 resolution, Poisson, repeats
bash code/run_research.sh > logs/research.log 2>&1      # ViSpec / EAGLE-1/2 research-code setting
$PY code/run_matrix.py --root "$HOME/bench" --only D   # second engine (SGLang)
echo "EVERYTHING_DONE $(date -u +%T)" >> status.txt
