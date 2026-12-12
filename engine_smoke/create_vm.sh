#!/bin/bash
# Create the spot A100 VM in the first zone with capacity, restoring the engine
# environment (boot) and the model/data cache (second disk) from snapshots.
# Retries all zones every 2 minutes until it succeeds or MAX_ROUNDS is reached.
NAME=${NAME:-vlmspec-a100}
BOOT_SNAP=vlmspec-a100-smoke-env-20261210
DATA_SNAP=vlmspec-a100-b-20261201
MAX_ROUNDS=${MAX_ROUNDS:-60}
ZONES=(us-central1-a us-central1-b us-central1-c us-central1-f us-east1-b us-west1-b us-west3-b
       us-west4-b europe-west4-a europe-west4-b asia-northeast1-a asia-northeast1-c asia-northeast3-b
       asia-southeast1-b asia-southeast1-c me-west1-b me-west1-c)

for round in $(seq 1 "$MAX_ROUNDS"); do
  for Z in "${ZONES[@]}"; do
    if gcloud compute instances create "$NAME" --zone="$Z" --machine-type=a2-highgpu-1g \
        --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
        --create-disk=boot=yes,name=$NAME-boot,source-snapshot=$BOOT_SNAP,type=pd-balanced,size=200,auto-delete=no \
        --create-disk=name=$NAME-data,source-snapshot=$DATA_SNAP,type=pd-balanced,size=300,device-name=olddata,auto-delete=no \
        --labels=project=vlmspec >/tmp/vlmspec_create.log 2>&1; then
      echo "CREATED_IN=$Z round=$round"
      exit 0
    fi
    reason=$(grep -o -E "ZONE_RESOURCE_POOL_EXHAUSTED[A-Z_]*|does not have enough resources|QUOTA_EXCEEDED|Quota '[A-Z_0-9]*' exceeded|not found|already exists" /tmp/vlmspec_create.log | head -1)
    echo "round $round $Z: ${reason:-$(tail -1 /tmp/vlmspec_create.log | cut -c1-120)}"
    # a failed create can leave restored disks behind; remove them before the next zone
    gcloud compute disks delete $NAME-boot $NAME-data --zone="$Z" --quiet >/dev/null 2>&1
  done
  sleep 120
done
echo "NO_CAPACITY after $MAX_ROUNDS rounds"
exit 1
