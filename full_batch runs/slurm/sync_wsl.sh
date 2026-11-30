#!/usr/bin/env bash
# Copy durable campaign artifacts to an operator-approved local destination.
set -Eeuo pipefail
sock=${1:?authenticated SSH control socket}
campaign=${2:?remote campaign directory}
destination=${3:?absolute local destination with sufficient space}
login=srk2211@insomnia.rcs.columbia.edu
[[ "$sock" =~ ^/[A-Za-z0-9_./-]+$ ]] || exit 2
test -S "$sock"
test "$(stat -c %u "$sock")" = "$(id -u)"
[[ "$campaign" =~ ^/insomnia001/depts/edu/users/srk2211/specvlm-[A-Za-z0-9]+$ ]] || exit 2
[[ "$destination" = /* ]] || exit 2
mkdir -p "$destination"
for part in manifests logs results; do
  mkdir -p "$destination/$part"
  rsync -rt --partial -e "ssh -S $sock -o BatchMode=yes" \
    "$login:$campaign/$part/" "$destination/$part/"
done
printf 'SYNCED %s\n' "$destination"
