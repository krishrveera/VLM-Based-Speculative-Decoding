#!/bin/bash
# Q2 research-code setting: ViSpec, EAGLE-1, EAGLE-2 and the pure-greedy baseline in
# MMSpec's own harness (batch 1, A100) at low (~256) and high (~1280) visual tokens.
# Works on a copy of the MMSpec repo; the original clone is never modified.
# Resumable: MMSpec skips finished questions and run_mmspec.sh logs each attempt.
set -euo pipefail
SRC=/mnt/old/home/krishrveera/MMSpec
DST=$HOME/MMSpec_res
export HF_HOME=/mnt/old/home/krishrveera/.cache/huggingface
export PATH=$HOME/venv-mmspec/bin:$PATH CUDA_VISIBLE_DEVICES=0

if [ ! -d "$DST" ]; then
  rsync -a --exclude results "$SRC/" "$DST/"
  # image size from the environment; defaults keep MMSpec's own 256-1280 token range
  python3 - "$DST/evaluation/utils.py" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
old = "        min_pixels = 256 * 28 * 28\n        max_pixels = 1280 * 28 * 28\n"
new = ("        min_pixels = int(os.environ.get(\"MMSPEC_MIN_PIXELS\", 256 * 28 * 28))\n"
       "        max_pixels = int(os.environ.get(\"MMSPEC_MAX_PIXELS\", 1280 * 28 * 28))\n")
assert s.count(old) == 1, "pixel anchor not found exactly once"
if "import os" not in s.split("def ")[0]:
    s = "import os\n" + s
open(p, "w").write(s.replace(old, new)); print("patched", p)
EOF
  mkdir -p "$DST/tools" && cp "$HOME/bench/code/mmspec_tools/"*.py "$HOME/bench/code/mmspec_tools/run_mmspec.sh" "$DST/tools/"
fi

# 300-question subset (first 50 per task by id), shared by both resolution splits
python3 - "$DST/dataset/MMSpec" <<'EOF'
import json, os, sys
root = sys.argv[1]
rows = [json.loads(l) for l in open(f"{root}/test/mmspec.jsonl") if l.strip()]
by = {}
for r in rows:
    by.setdefault(r.get("topic") or r.get("category"), []).append(r)
keep = [r for t in sorted(by) for r in sorted(by[t], key=lambda r: r["id"])[: (len(by[t]) + 1) // 2]]
for res in ("low", "high"):
    d = f"{root}/test_half_{res}"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/mmspec.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    if not os.path.exists(f"{d}/images"):
        os.symlink(f"{root}/test/images", f"{d}/images")
print("subset", len(keep), "questions")
EOF

[ "${SETUP_ONLY:-0}" = 1 ] && { echo SETUP_ONLY_DONE; exit 0; }
cd "$DST"
for RES in low high; do
  if [ "$RES" = low ]; then T=256; else T=1280; fi
  export MMSPEC_MIN_PIXELS=$((T * 28 * 28)) MMSPEC_MAX_PIXELS=$((T * 28 * 28))
  echo "=== research setting, $RES ($T visual tokens) $(date -u +%T)"
  bash tools/run_mmspec.sh "test_half_$RES" baseline_greedy vispec eagle eagle2 || true
done
echo RESEARCH_DONE
