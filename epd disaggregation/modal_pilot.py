"""Bounded Modal launcher. Run from this directory, after CPU staging."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import modal
import budget
import stage

app = modal.App("specepd-pilot")
GPU = os.getenv("SPECEPD_GPU", "auto")
if GPU not in ("auto", "A100-80GB", "L40S"):
    raise ValueError("Unsupported pilot hardware")
# A single input selects one three-device host. No racing GPU Functions.
ALLOCATION = ["A100-80GB:3", "L40S:3"] if GPU == "auto" else GPU + ":3"
QUEUE_S = 6 * 60 * 60
results = modal.Volume.from_name("specepd-results-v1", create_if_missing=True)
ledger = modal.Dict.from_name("specepd-reservations-v1", create_if_missing=True)
CODE = ("budget", "stage", "engine", "traces", "hooks", "pilot")
image = stage.image.add_local_python_source(*CODE)
common = dict(image=image, min_containers=0, max_containers=1, retries=0, scaledown_window=5)
mount = {stage.ROOT: stage.assets.read_only()}


def inputs(params):
    import traces
    os.environ["HF_HUB_OFFLINE"] = "1"
    folder = stage.ROOT / params["assets"]["manifest_sha256"]
    return traces.preload(folder, params["target"])


@app.function(**common, volumes=mount, timeout=240, cpu=(2, 4), memory=(8192, 16384))
def check(params):
    import engine
    ready = params["assets"]
    for role, model in ready["models"].items():
        folder = Path(params[role])
        if stage.sha(folder / "config.json") != model["config_sha256"]:
            raise ValueError("Mismatched config for " + role)
        for name, size in model["shards"].items():
            if (folder / name).stat().st_size != size:
                raise ValueError("Incomplete checkpoint " + name)
    items = inputs(params)
    if len(items) != 34:
        raise ValueError("Verify the caption subset")
    print("Rendered all", len(items), "prompts offline", flush=True)
    versions = stage.versions()
    print(versions, flush=True)
    if versions["sglang"].split("+")[0] != "1.0.0":
        raise RuntimeError("Unexpected SGLang package")
    engine.check(params["target"], params["draft"], params["topology"])
    return versions


@app.function(**common, volumes={**mount, "/runs": results}, gpu=ALLOCATION,
              cpu=(8, 12), memory=(49152, 98304), startup_timeout=budget.STARTUP,
              timeout=budget.TIMEOUT, single_use_containers=True)
def measure(params):
    start = time.monotonic()
    import pilot
    slot = params["attempt"]
    if time.time() > params["queue_until"]:
        raise TimeoutError("Capacity arrived after queue expiry")
    if ledger.get(params["reservation_key"]) != params or not ledger.put(
            f"started-{slot}", True, skip_if_exists=True):
        raise RuntimeError("Missing or duplicate GPU reservation")
    return pilot.execute(Path("/runs") / params["run_id"], params, inputs(params), results.commit, start)


def configuration(run_id, topology):
    if topology not in {"EPD", "E+PD"} or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", run_id):
        raise ValueError("Check run ID and topology")
    import workload
    workload.validate()
    manifest = stage.sha(stage.HERE / "manifest.json")
    ready = json.loads(b"".join(stage.assets.read_file(f"/{manifest}/ready.json")))
    if (ready["manifest_sha256"], ready["image"]) != (manifest, stage.IMAGE):
        raise ValueError("Assets do not match")
    for role, (name, rev) in stage.MODELS.items():
        m = ready["models"][role]
        if (m["repo"], m["revision"]) != (name, rev):
            raise ValueError("Wrong model revision")
    digest = hashlib.sha256((manifest + topology + stage.IMAGE + GPU).encode())
    for module in (*CODE, "modal_pilot"):
        digest.update((stage.HERE / (module + ".py")).read_text(encoding="utf-8").encode())
    return dict(run_id=run_id, topology=topology, gpu=GPU, config_hash=digest.hexdigest(), assets=ready,
                **{k: (stage.ROOT / rev).as_posix() for k, (_, rev) in stage.MODELS.items()})


def write_local(state):
    import summarize
    import traces
    state = traces.public_checkpoint(state)
    path = stage.HERE / "runs" / state["run_id"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "pilot.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summarize.write(path), state["attempts"][-1]["status"], state["completed"])


def download(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", run_id):
        raise ValueError("Invalid run ID")
    return json.loads(b"".join(results.read_file("/" + run_id + "/pilot.json")))


def cpu_preflight(params):
    print("Configuration", params["config_hash"], flush=True)
    params["assets"]["versions"] = check.remote(params)
    print("CPU preflight", params["assets"]["versions"], flush=True)


def reservations():
    # Legacy unassigned family-specific requests share their eventual start key.
    previous = []
    while True:
        slot = str(len(previous) + 1)
        item = next((value for suffix in ("-auto", "-L40S-wait", "-L40S", "")
                     if (value := ledger.get(slot + suffix))), None)
        if not item:
            return previous
        if item["attempt"] != int(slot):
            raise ValueError("Inconsistent launch ledger")
        previous.append(item)


def prior_usage(previous, run_id):
    """Read actual completed starts, preserving full reservations for missing evidence."""
    meter = stage.HERE / "runs" / "meter.json"
    apps = json.loads(meter.read_bytes())["apps"] if previous and meter.exists() else {}
    used = 0
    for old in previous:
        if not ledger.get("started-" + str(old["attempt"])):
            raise ValueError("Resolve the pending capacity request before retrying")
        state = download(old["run_id"])
        attempt, = [a for a in state["attempts"] if a["app_id"] == old["app_id"]]
        if not attempt.get("end"):
            raise ValueError("Previous attempt has no terminal checkpoint")
        old["duration_s"] = attempt["duration_s"]
        if old["run_id"] != run_id and old["attempt"] == state["attempts"][-1]["attempt"]:
            used += len(state["started_cells"])
    return apps, used


@app.local_entrypoint()
def main(run_id: str, credits: float = 0, topology: str = "EPD", preflight: bool = False,
         smoke: bool = False, retry_fix: str = "", fetch: bool = False, unassigned_call: str = ""):
    if fetch:
        write_local(download(run_id))
        return
    params = configuration(run_id, topology)
    if preflight:
        if not budget.RESERVE <= credits < float("inf") or smoke or unassigned_call or retry_fix:
            raise ValueError("CPU preflight needs verified credits and no GPU launch options")
        cpu_preflight(params)
        return
    previous = reservations()
    key = str(len(previous) + 1)
    if unassigned_call:
        # A cancelled capacity request can move to the fallback family only if
        # it never acquired a task. Both records keep the same atomic start key.
        queued = previous[-1]
        apps = json.loads(subprocess.check_output(["modal", "app", "list", "--json"]))
        stopped = any(a["app_id"] == queued["app_id"] and a["state"] == "stopped" for a in apps)
        call_info, = modal.FunctionCall.from_id(unassigned_call).get_call_graph()
        slot = queued["attempt"]
        if not (GPU == "auto" and queued.get("gpu") != "auto"
                and call_info.function_name == "measure" and call_info.status.name == "TERMINATED"
                and not call_info.task_id and stopped and not ledger.get(f"started-{slot}")):
            raise ValueError("Combined queue requires a stopped, unassigned single-family call")
        if json.loads(subprocess.check_output(["modal", "container", "list", "--app-id",
                                                queued["app_id"], "--json"])):
            raise RuntimeError("Capacity request still has a container")
        key = f"{slot}-auto"
        params["unassigned"] = dict(app_id=queued["app_id"], call_id=unassigned_call)
        previous = previous[:-1]
    if previous:
        last = previous[-1]
        if last["run_id"] == run_id:
            if last["config_hash"] != params["config_hash"]:
                raise ValueError("Choose a new run ID for a changed configuration")
            saved = download(run_id)
            if saved["attempts"][-1]["status"] == "complete":
                write_local(saved)
                return
            if set(saved["started_cells"]) != set(saved["completed"]):
                raise ValueError("A partially measured trace cannot be repeated")
    apps, used = prior_usage(previous, run_id)
    if used >= 12:
        raise ValueError("Pilot cell limit reached")
    params["other_cells"] = used
    reserve = budget.reservation(credits, previous, apps)
    if GPU == "L40S":
        reserve["cumulative_estimate_usd"] = round(reserve["cumulative_estimate_usd"]
                                                  - 3 * .70 * reserve["reserved_s"] / 3600, 3)
    print("Conservative reservation with CPU and storage reserve", reserve, flush=True)
    if previous:
        if not retry_fix.strip():
            raise ValueError("Specify the startup/integration fix via --retry-fix")
        if json.loads(subprocess.check_output(["modal", "container", "list", "--app-id",
                                                last["app_id"], "--json"])):
            raise RuntimeError("Previous container still active")
    cpu_preflight(params)
    slot = len(previous) + 1
    params.update(reserve, attempt=slot, app_id=app.app_id, smoke=smoke, retry_fix=retry_fix)
    params.update(reservation_key=key, queue_until=time.time() + QUEUE_S)
    if not ledger.put(key, params, skip_if_exists=True):
        raise RuntimeError("Concurrent launch, reservation already exists")
    call = measure.spawn(params)
    ledger.put("call-" + key, call.object_id)
    print("GPU call", call.object_id, ALLOCATION, "queue limit (s)", QUEUE_S, flush=True)
    try:
        # The 1,020 s function timeout is independent of waiting for a host.
        state = call.get(timeout=QUEUE_S)
    except TimeoutError:
        if not ledger.get(f"started-{slot}"):
            call.cancel(terminate_containers=True)
            raise RuntimeError("No timely GPU start, check containers before retrying")
        try:
            state = call.get(timeout=reserve["reserved_s"] - budget.STARTUP - 30)
        except TimeoutError:
            call.cancel(terminate_containers=True)
            raise
    write_local(state)
    if state["attempts"][-1]["status"] == "failed":
        raise RuntimeError("Stopped after checkpointing the failure. Inspect the private logs.")
