"""One host, one pass. Private logs and token IDs never leave the results Volume."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import time
import traceback

from budget import HOURLY
import engine
import traces


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def hardware(gpu="A100-80GB"):
    def smi(*args):
        return subprocess.check_output(["nvidia-smi", *args], timeout=10, text=True).strip()
    inventory = smi("--query-gpu=index,uuid,name,memory.total,pci.bus_id,driver_version",
                    "--format=csv,noheader")
    devices = inventory.splitlines()
    family = next((model for model in ("A100-80GB", "L40S")
                   if all(all(part in row for part in model.split("-")) for row in devices)), None)
    if (len(devices) != 3 or len({r.split(",")[1].strip() for r in devices}) != 3
            or not family or gpu not in ("auto", family)):
        raise RuntimeError("Unexpected GPU allocation: " + inventory)
    info = dict(gpu=family, devices=devices, listing=smi("-L"),
                visible=os.getenv("CUDA_VISIBLE_DEVICES"))
    # Some Modal hosts expose the inventory but deny NVML topology queries.
    # Keep the error and a separate CUDA capability check. Never infer NVLink.
    try:
        matrix = subprocess.run(["nvidia-smi", "topo", "-m"], timeout=10,
                                capture_output=True, text=True)
        info.update(topo_exit=matrix.returncode, topology=matrix.stdout.strip(),
                    topo_stderr=matrix.stderr.strip())
    except subprocess.TimeoutExpired:
        info["topology"] = "unavailable (timeout)"
    import torch
    if torch.cuda.device_count() != 3:
        raise RuntimeError("Expected three CUDA-visible devices")
    try:
        info["peer_access"] = [
            [torch.cuda.can_device_access_peer(i, j) if i != j else None for j in range(3)]
            for i in range(3)
        ]
    except RuntimeError as exc:
        info["peer_error"] = str(exc)
    print("CUDA inventory", info, flush=True)
    return info


def transfer_probe(features, decoder):
    """One-way D→E copy only. No drafter, RPC or verifier on this path."""
    import torch
    samples = []
    if not torch.cuda.can_device_access_peer(decoder, 0):
        return dict(status="peer access unavailable")
    for f in features:
        if f["phase"] != "draft_extend" or f["bytes"] > 8 * 2**20:
            continue
        x = torch.zeros(f["shape"], dtype=getattr(torch, f["dtype"]), device=f"cuda:{decoder}")
        y = torch.empty_like(x, device="cuda:0")
        torch.cuda.synchronize(decoder)
        durations = []
        for _ in range(11):
            start = time.perf_counter()
            y.copy_(x, non_blocking=True)
            torch.cuda.synchronize(decoder)
            torch.cuda.synchronize(0)
            durations.append(1000 * (time.perf_counter() - start))
        samples.append(dict(**f, median_ms=median(durations[1:])))
        if len(samples) == 3:
            break
    return dict(status="copy only" if samples else "no observed shape", samples=samples)


def execute(root, params, prepared, commit, start):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    state_path = root / "pilot.json"
    attempt = params["attempt"]
    out = root / f"attempt-{attempt}"
    out.mkdir(exist_ok=False)
    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        if state["config_hash"] != params["config_hash"]:
            raise ValueError("Refuse to resume a different configuration")
    else:
        state = dict(run_id=params["run_id"], topology=params["topology"], config_hash=params["config_hash"],
                     assets=params["assets"], attempts=[], cells={}, warmups={}, started_cells=[])
    status = dict(app_id=params["app_id"], attempt=attempt, start=now(), status="starting",
                  prior_accounted_s=params.get("prior_accounted_s", 0),
                  reserved_s=params["reserved_s"], cumulative_estimate_usd=params["cumulative_estimate_usd"])
    state["attempts"].append(status)
    deadline = start + params["deadline_s"]

    def checkpoint():
        status["duration_s"] = round(time.monotonic() - start, 3)
        rate = HOURLY - (3 * (2.69 - 1.99) if state.get("gpu") == "L40S" else 0)
        status["function_estimate_usd"] = round(status["duration_s"] * rate / 3600, 4)
        state["completed"] = list(state["cells"])
        save(state_path, state)
        commit()
        print(status["status"], state["completed"], status["duration_s"], flush=True)

    class Deadline(BaseException):
        pass

    def expire(*_):
        raise Deadline()

    def record(mode, trace, url, worker):
        key = f"{mode}-{trace}"
        warm = trace == "warmup"
        if not warm:
            if key in state["started_cells"] or len(state["started_cells"]) + params.get("other_cells", 0) >= 12:
                raise RuntimeError("Refuse to repeat measured work")
            state["started_cells"].append(key)
            status["status"] = "running " + key
            checkpoint()
        result = traces.run(url, prepared, trace, state.get("T_s"))
        summary = result["summary"]
        save(out / (key + ".json"), result)
        result["attempt"] = attempt
        result["profile"] = profile = engine.profile(worker, summary["start"], summary["finish"])
        if mode == "B":
            baseline = state["warmups"]["A"] if warm else state["cells"]["A-" + trace]
            raw = root / ("attempt-%s" % baseline["attempt"]) / ("A-" + trace + ".json")
            result["comparison"] = traces.compare(json.loads(raw.read_bytes()), result)
            if warm and params["smoke"]:
                role = "D" if state["topology"] == "EPD" else "PD"
                def predictions(folder):
                    path = folder / (role + ".jsonl")
                    return [row for line in path.read_text().splitlines()
                            if (row := json.loads(line))["phase"] == "target_probe"]
                a_folder = raw.parent / ("A" if role == "D" else "A-combined")
                state["target_check"] = traces.target_check(
                    json.loads(raw.read_bytes())["requests"], result["requests"],
                    predictions(a_folder), predictions(worker))
        if warm:
            state["warmups"][mode] = traces.compact(result)
        else:
            state["cells"][key] = traces.compact(result)
        if key == "A-light" and not summary["failed"]:
            state["T_s"] = summary["e2e_ms"] / 1000
        status["status"] = "recorded " + key
        checkpoint()
        print(key, summary, flush=True)
        if summary["failed"]:
            raise RuntimeError(next(r["error"] for r in result["requests"] if "error" in r))
        if warm and not summary["distinct"]:
            raise RuntimeError("Warmup captions indistinguishable")
        if profile["encoder_images"] != len(result["requests"]) or profile["local_image_calls"]:
            raise RuntimeError(f"{key}: cold remote encoding unverified, observed "
                               f"{profile['encoder_images']} remote images and "
                               f"{profile['local_image_calls']} local vision calls")
        if mode == "B" and not (profile["draft_calls"] and profile["verify_calls"]
                                and summary["spec_verify_ct"]):
            raise RuntimeError("No observed local draft and verification pair")

    try:
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, max(.01, deadline - time.monotonic()))
        status["hardware"] = hardware(params.get("gpu", "A100-80GB"))
        family = status["hardware"].get("gpu", params.get("gpu"))
        if state.get("gpu", family) != family:
            raise RuntimeError("Refuse to mix GPU families within a run")
        state["gpu"] = family
        checkpoint()
        for mode in ("A", "B"):
            pending = [t for t in ("light", "burst", "busy") if mode + "-" + t not in state["cells"]]
            if not pending and not params["smoke"]:
                continue
            if deadline - time.monotonic() < 90:
                raise Deadline()
            while True:
                worker = out / (mode if state["topology"] == "EPD" else mode + "-combined")
                status["status"] = "starting " + mode
                checkpoint()
                try:
                    with engine.serve(mode, params["target"], params["draft"], worker, deadline,
                                      topology=state["topology"], probe=params["smoke"]) as url:
                        record(mode, "warmup", url, worker)
                        for trace in ([] if params["smoke"] else pending):
                            if deadline - time.monotonic() < 45:
                                raise Deadline()
                            record(mode, trace, url, worker)
                    break
                except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
                    # The serving context has stopped the original workers.
                    # Only a P/D split or router startup failure can change
                    # placement, before a single timed request on this host.
                    reason = str(exc)
                    split_error = (reason.startswith(("P exited", "D exited", "router exited", "P resolved", "D resolved"))
                                   or bool(state["warmups"].get("A", {}).get("summary", {}).get("failed"))
                                   or "sgl-router" in reason
                                   or ("readiness timed out" in reason and "'E'" not in reason)
                                   or "mooncake" in reason.lower())
                    if not (split_error and mode == "A" and state["topology"] == "EPD"
                            and not state["started_cells"] and deadline - time.monotonic() > 360):
                        raise
                    (out / "split-error.log").write_text(traceback.format_exc())
                    if (out / "A-warmup.json").exists():
                        (out / "A-warmup.json").rename(out / "split-warmup.json")
                    state["warmups"].pop("A", None)
                    status["placement_change"] = "EPD startup failed, using E+PD on the same host"
                    print(status["placement_change"], reason[-1200:], flush=True)
                    state["topology"] = "E+PD"
        if "B-light" in state["cells"] and deadline - time.monotonic() > 30:
            try:
                state["copy_probe"] = transfer_probe(state["cells"]["B-light"]["profile"]["features"],
                                                     2 if state["topology"] == "EPD" else 1)
            except Exception as exc:
                state["copy_probe"] = dict(status=type(exc).__name__)
        status["status"] = "smoke complete" if params["smoke"] else "complete"
    except Deadline:
        status["status"] = "application deadline"
    except Exception as exc:
        status["status"] = "failed"
        status["error_type"] = type(exc).__name__
        (out / "failure.log").write_text(traceback.format_exc())
        print(traceback.format_exc()[-3000:], flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        status["end"] = now()
        checkpoint()
    return state
