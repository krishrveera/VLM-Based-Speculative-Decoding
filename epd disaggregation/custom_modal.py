"""One bounded same-host PyTorch C/D trial. The existing ledger covers all prior starts."""
import hashlib
import json
import time
from pathlib import Path
import modal
import budget
import stage

app = modal.App("specepd-custom")
mount = {stage.ROOT: stage.assets.read_only()}
source = ("stage", "traces", "custom_model", "custom_schedule", "pilot", "engine", "budget")
image = stage.image.add_local_python_source(*source)
results = modal.Volume.from_name("specepd-results-v1")
ledger = modal.Dict.from_name("specepd-reservations-v1")
gpu = ["A100-80GB:3", "L40S:3"]


def items(params):
    import custom_model
    return custom_model.prepare(params, stage.ROOT / params["assets"]["manifest_sha256"])


@app.function(image=image, volumes=mount, cpu=2, memory=16384, retries=0, timeout=240)
def check(params):
    from safetensors import safe_open
    from transformers import Qwen2_5_VLForConditionalGeneration
    with safe_open(Path(params["draft"]) / "model.safetensors", framework="pt") as f:
        assert f.get_slice("fc.weight").get_shape() == [3584, 10752]
    data = items(params)
    assert len(data) == 34 and all(x.input_ids.shape[0] == 1 for _, x in data)
    print("Offline caption inputs ready", len(data), data[0][1].input_ids.shape, flush=True)
    return stage.versions()


def match(a, b):
    if list(sorted(a)) != list(sorted(b)):
        raise ValueError("unpaired requests")
    diffs = []
    for qid in a:
        x, y = a[qid], b[qid]
        if x != y:
            index = next((i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), min(len(x), len(y)))
            diffs.append(dict(id=qid, index=index, lengths=[len(x), len(y)]))
    return dict(checked=len(a), changed=len(diffs), first=diffs[0] if diffs else None)


@app.function(image=image, volumes={**mount, "/runs": results}, gpu=gpu,
              cpu=(8, 12), memory=(49152, 98304), startup_timeout=budget.STARTUP,
              timeout=budget.TIMEOUT, max_containers=1, min_containers=0, retries=0,
              scaledown_window=5, single_use_containers=True)
def measure(params):
    import traceback
    import pilot
    import custom_schedule
    import custom_model
    start = time.monotonic()
    slot = params["attempt"]
    if time.time() > params["queue_until"] or ledger.get(params["reservation_key"]) != params or not ledger.put(
            f"started-{slot}", True, skip_if_exists=True):
        raise RuntimeError("Expired or invalid reservation")
    root = Path("/runs") / params["run_id"]
    root.mkdir(parents=True, exist_ok=False)
    attempt = dict(app_id=params["app_id"], attempt=slot, start=pilot.now(), status="starting",
                   prior_accounted_s=params["prior_accounted_s"], reserved_s=params["reserved_s"],
                   cumulative_estimate_usd=params["cumulative_estimate_usd"])
    state = dict(run_id=params["run_id"], attempts=[attempt], config_hash=params["config_hash"],
                 assets=params["assets"], started_cells=[], cells={}, warmups={}, topology="custom EPD",
                 placement=dict(encode=0, draft=0, prefill=1, decode=2), proposals=1,
                 T_s=params["T_s"], burst_reference="specepd-1216-r3", skip_at_images=2)
    deadline = start + params["deadline_s"]

    def save(status):
        attempt.update(status=status, duration_s=round(time.monotonic()-start, 3))
        pilot.save(root / "pilot.json", state)
        results.commit()
        print(status, attempt["duration_s"], flush=True)

    try:
        attempt["hardware"] = pilot.hardware("auto")
        save("loading")
        model = custom_model.Model(params)
        data = items(params)
        greedy, reference = {}, {}
        for trace, count, limit in (("warmup", 2, 1), ("burst", 16, None),
                                    ("light", 8, 1), ("busy", 32, 8)):
            warm = trace == "warmup"
            group = data[:2] if warm else data[2:2+count]
            T = state["T_s"]
            offsets = ([0.]*4 + [.25*T]*8 + [.65*T]*4) if trace == "burst" else [0.]*count
            for mode in (("greedy", "C", "D") if warm else ("C", "D")):
                key = mode + "-" + trace
                if deadline - time.monotonic() < 45:
                    raise TimeoutError("cleanup deadline")
                if not warm:
                    if params["other_cells"] + len(state["started_cells"]) >= 12:
                        raise RuntimeError("cell limit reached")
                    state["started_cells"].append(key)
                save("starting " + key)
                stats, private = custom_schedule.run(model, mode, group, offsets, deadline, limit)
                pilot.save(root / (key + ".json"), private)
                ids = private["ids"]
                if mode == "greedy":
                    greedy = ids
                if warm:
                    stats["vs_greedy"] = match(greedy, ids)
                    if len({tuple(seq) for seq in ids.values()}) != len(ids):
                        raise RuntimeError("indistinguishable images")
                if mode == "C":
                    reference = ids
                if mode == "D":
                    stats["vs_C"] = match(reference, ids)
                state["warmups" if warm else "cells"][key] = stats
                save("finished " + key)
                print(key, stats["summary"], stats.get("vs_C"), flush=True)
        status = "complete"
    except Exception as exc:
        status = "failed"
        attempt["error_type"] = type(exc).__name__
        (root / "failure.log").write_text(traceback.format_exc())
        print(traceback.format_exc()[-2500:], flush=True)
    attempt["end"] = pilot.now()
    save(status)
    return state


@app.local_entrypoint()
def main(run_id: str, credits: float = 0, fetch: bool = False, preflight: bool = False):
    import modal_pilot as base
    if fetch:
        state = base.download(run_id)
    else:
        import subprocess
        if not 1 <= credits < float("inf"):
            raise ValueError("Supply verified available credits")
        params = base.configuration(run_id, "EPD")
        digest = hashlib.sha256(params["config_hash"].encode())
        for name in ("custom_modal", "custom_schedule", "custom_model"):
            digest.update((stage.HERE / (name + ".py")).read_bytes())
        params["config_hash"] = digest.hexdigest()
        previous = base.reservations()
        key = str(len(previous) + 1)
        if previous and not ledger.get("started-" + str(len(previous))):
            pending = previous[-1]
            original = str(len(previous))
            call_id = ledger.get("call-" + original)
            old, = modal.FunctionCall.from_id(call_id).get_call_graph()
            apps = json.loads(subprocess.check_output(["modal", "app", "list", "--json"]))
            if (old.status.name != "TERMINATED" or old.task_id or
                    not any(r["app_id"] == pending["app_id"] and r["state"] == "stopped"
                            for r in apps)):
                raise ValueError("Previous GPU request still pending or assigned")
            key = original + "-auto"
            params["unassigned"] = dict(app_id=pending["app_id"], call_id=call_id)
            previous.pop()
        if any(p["run_id"] == run_id for p in previous):
            raise ValueError("Existing run. Retrieve via --fetch")
        apps, used = base.prior_usage(previous, run_id)
        if used + 6 > 12:
            raise ValueError("Insufficient remaining measured cells")
        if previous and json.loads(subprocess.check_output(
                ["modal", "container", "list", "--app-id", previous[-1]["app_id"], "--json"])):
            raise ValueError("Prior pilot still active")
        reserve = budget.reservation(credits, previous, apps)
        print("Budget", reserve, "prior cells", used, flush=True)
        params["assets"]["versions"] = check.remote(params)
        if preflight:
            return
        t = json.loads((stage.HERE / "runs/specepd-1216-r3/pilot.json").read_bytes())["T_s"]
        slot = len(previous) + 1
        params.update(reserve, attempt=slot, app_id=app.app_id, T_s=t, other_cells=used,
                      queue_until=time.time() + base.QUEUE_S)
        params["reservation_key"] = key
        if not ledger.put(key, params, skip_if_exists=True):
            raise ValueError("Concurrent pilot")
        call = measure.spawn(params)
        print("GPU call", call.object_id, flush=True)
        ledger.put("call-" + key, call.object_id)
        try:
            state = call.get(timeout=base.QUEUE_S)
        except TimeoutError:
            if not ledger.get(f"started-{slot}"):
                call.cancel(terminate_containers=True)
                raise
            state = call.get(timeout=budget.TIMEOUT + 90)
    path = stage.HERE / "runs" / run_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "pilot.json").write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(state["attempts"][-1]["status"], list(state["cells"]))
