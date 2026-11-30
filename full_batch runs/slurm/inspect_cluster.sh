#!/usr/bin/env bash
# Read-only, short login-node inspection. No inference, compilation, or downloads.
set -uo pipefail
hostname
id
squeue --me -o '%i %T %M %R %j'
sinfo -N -p burst -o '%N %G %t'
scontrol show partition burst
sacctmgr -nP show assoc where user="$USER" format=account,partition,qos,defaultqos
sacctmgr -nP show qos format=name,maxwall,maxtresperjob,maxtresperuser,maxjobsperuser,maxsubmitjobsperuser
df -h /insomnia001/depts/edu/users/"$USER" "$HOME"
command -v apptainer || true
command -v python3 || true
ls -ld /insomnia001/depts/edu/users/"$USER"/* 2>/dev/null | head -n 30
