#!/bin/bash
# After the main sequence finishes, rerun stage C so cells added later (Poisson 6 and 8 req/s)
# are filled in, then mark EXTRA_DONE. Safe to start more than once: finished cells are skipped.
cd "$HOME/bench"
while ! grep -q EVERYTHING_DONE status.txt 2>/dev/null; do sleep 60; done
pgrep -f "bash code/run_everything.sh" >/dev/null && exit 0  # a resumed full run will finish first
$HOME/venv-vllm/bin/python code/run_matrix.py --root "$HOME/bench" --only C
echo "EXTRA_DONE $(date -u +%T)" >> status.txt
