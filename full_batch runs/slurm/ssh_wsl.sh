#!/usr/bin/env bash
# Feed a short literal script on stdin from Windows; normalize CRLF before remote Bash.
set -euo pipefail
sock=${1:?operator-provided SSH control socket}
login=${2:-srk2211@insomnia.rcs.columbia.edu}
test -S "$sock" || { echo "No control socket at $sock" >&2; exit 2; }
test "$(stat -c %u "$sock")" = "$(id -u)" || { echo 'Socket belongs to another WSL user' >&2; exit 2; }
ssh -S "$sock" -O check "$login" >&2
tr -d '\r' | ssh -S "$sock" -o BatchMode=yes "$login" bash -l -s
