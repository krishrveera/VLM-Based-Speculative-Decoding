#!/bin/bash
# Copy benchmark results, status and client logs from the VM into serving_bench/results_a100/.
ZONE=${ZONE:-asia-northeast3-b}
DEST="$(cd "$(dirname "$0")" && pwd)/results_a100"
mkdir -p "$DEST"
# serving benchmark (results, status, client logs) plus the research-code (MMSpec harness) results
gcloud compute ssh vlmspec-a100 --zone="$ZONE" --quiet --command='cd ~/bench && tar czf /tmp/bench_results.tgz results status.txt environment.txt $(ls logs/*.log | grep -v server_) $( [ -d ~/MMSpec_res/results ] && echo "-C $HOME MMSpec_res/results" ) 2>/dev/null; ls -la /tmp/bench_results.tgz | awk "{print \$5}"' < /dev/null
gcloud compute scp vlmspec-a100:/tmp/bench_results.tgz "$DEST/" --zone="$ZONE" --quiet
tar xzf "$DEST/bench_results.tgz" -C "$DEST" && rm "$DEST/bench_results.tgz"
echo "pulled to $DEST"
