#!/bin/bash
# Runs at every boot (crontab @reboot): remount the data disk, then resume the
# benchmark if ~/bench/AUTORUN exists and it is not already running.
sleep 20
DEV=$(sudo blkid -L vlmspec-old)
sudo mkdir -p /mnt/old
mountpoint -q /mnt/old || sudo mount "$DEV" /mnt/old
echo "$(date -u +%FT%T) boot: mounted $DEV"
if [ -f "$HOME/bench/AUTORUN" ] && ! pgrep -f "bash code/run_everything.sh" >/dev/null; then
  cd "$HOME/bench" && echo "$(date -u +%T) RESUME after boot" >> status.txt
  setsid nohup bash code/run_everything.sh >> logs/run_everything.log 2>&1 < /dev/null &
  echo "$(date -u +%FT%T) resumed run_everything.sh"
fi
# also (re)start the extra pass that runs after the main sequence
if [ -f "$HOME/bench/AUTORUN" ] && ! pgrep -f "post_extra.sh" >/dev/null; then
  setsid nohup bash "$HOME/bench/code/post_extra.sh" >> "$HOME/bench/logs/post_extra.log" 2>&1 < /dev/null &
fi
