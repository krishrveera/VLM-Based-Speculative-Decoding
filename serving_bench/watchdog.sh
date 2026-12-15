#!/bin/bash
# Local watchdog: restart the spot VM whenever it is preempted (the VM resumes the
# benchmark on boot). Exits when the benchmark reports EVERYTHING_DONE.
NAME=${NAME:-vlmspec-a100}
ZONE=${ZONE:-asia-northeast3-b}
while true; do
  st=$(gcloud compute instances describe "$NAME" --zone="$ZONE" --format="value(status)" 2>/dev/null)
  case "$st" in
    TERMINATED|STOPPED)
      echo "$(date -u +%T) VM $st (preempted); restarting"
      gcloud compute instances start "$NAME" --zone="$ZONE" >/dev/null 2>&1 \
        && echo "$(date -u +%T) VM restarted" || echo "$(date -u +%T) restart failed (no capacity?), retrying"
      ;;
    RUNNING)
      done=$(gcloud compute ssh "$NAME" --zone="$ZONE" --quiet \
        --command='grep -c EXTRA_DONE ~/bench/status.txt 2>/dev/null' < /dev/null 2>/dev/null | tail -1)
      [ "${done:-0}" -ge 1 ] 2>/dev/null && { echo "$(date -u +%T) EXTRA_DONE (all stages finished)"; exit 0; }
      ;;
  esac
  sleep 60
done
