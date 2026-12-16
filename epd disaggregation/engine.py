"""Modal-only SGLang workers. Reuse serving_bench/run_matrix.py's process-group design."""
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import shutil
import signal
from statistics import fmean, median
import subprocess
import sys
import time
from urllib.request import urlopen


HOST = "127.0.0.1"
PORT = {"E": 30000, "P": 30100, "PD": 30100, "D": 30200, "router": 30300}
URL = {role: f"http://{HOST}:{port}" for role, port in PORT.items()}
CHAIN = dict(speculative_algorithm="EAGLE3", speculative_num_steps=3,
             speculative_eagle_topk=1, speculative_num_draft_tokens=4)
# The bootstrap receiver's periodic /health runs full dummy image forwards.
# We still exercise the encoder and check readiness before each mode.
WORKER_ENV = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1",
                  SGLANG_HOST_IP=HOST, SGLANG_RUST_SERVER="0", SGLANG_VLM_CACHE_SIZE_MB="0",
                  SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL="0",
                  SGLANG_ENCODER_MAX_BATCH_SIZE="1", MOONCAKE_PROTOCOL="tcp")


def mapping(topology, visible):
    if topology not in ("EPD", "E+PD"):
        raise ValueError(topology)
    devices = [d.strip() for d in visible.split(",")]
    if len(devices) != 3 or len(set(devices)) != 3 or not all(devices):
        raise ValueError("Expected the three distinct GPUs of one Modal allocation")
    roles = ["E", "P", "D"] if topology == "EPD" else ["E", "PD"]
    return dict(zip(roles, devices))


def command(role, mode, target, draft):
    if mode not in ("A", "B"):
        raise ValueError("No remote EAGLE execution path")
    if role == "router":
        return [shutil.which("sgl-router") or "/opt/sglang/bin/sgl-router",
                "--host", HOST, "--port", str(PORT[role]), "--model-id", str(target),
                "--no-tokenizer", "--policy", "power_of_two", "--retry-max-attempts", "1",
                "--worker-urls", URL["P"], URL["D"]]
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("hooks.py")),
           "--model-path", str(target), "--host", HOST, "--port", str(PORT[role]),
           "--dtype", "bfloat16", "--tp-size", "1", "--random-seed", "42",
           "--disable-radix-cache", "--mm-preprocess-cache-size-mb", "0",
           "--disable-prefill-cuda-graph", "--disable-decode-cuda-graph",
           "--encoder-transfer-backend", "zmq_to_scheduler"]
    if role == "E":
        return cmd + ["--encoder-only"]
    cmd += ["--context-length", "8192", "--max-running-requests", "16",
            "--attention-backend", "flashinfer", "--enable-deterministic-inference",
            "--mem-fraction-static", "0.7", "--max-total-tokens", "32768",
            "--chunked-prefill-size", "-1", "--skip-server-warmup"]
    if role in ("P", "PD"):
        cmd += ["--language-only", "--encoder-urls", URL["E"]]
    if role in ("P", "D"):
        cmd += ["--disaggregation-mode", "prefill" if role == "P" else "decode",
                "--disaggregation-transfer-backend", "mooncake_tcp"]
    if role == "D":
        # The implicit host_pool backup requires cgroup memory stats missing
        # on the observed Modal host. Preserve retraction with per-request KV.
        cmd += ["--disaggregation-decode-retraction-backup", "cpu_tensor"]
    if mode == "B":
        cmd += ["--speculative-draft-model-path", str(draft)]
        for name, value in CHAIN.items():
            cmd += ["--" + name.replace("_", "-"), str(value)]
    return cmd


def check(target_path="/target", draft_path="/draft", topology="EPD"):
    """Validate every launch argument in the pinned container without allocating GPUs."""
    os.environ.update(WORKER_ENV)
    from sglang.srt.environ import envs
    from sglang.srt.server_args import prepare_server_args

    if envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get() != 0:
        raise RuntimeError("Periodic encoder probes still enabled")
    roles = list(mapping(topology, "0,1,2"))
    if topology == "EPD":
        roles.append("router")
    for role in roles:
        cmd = command(role, "B", target_path, draft_path)
        if role == "router":
            help_text = subprocess.check_output([cmd[0], "--help"], text=True, timeout=15)
            for flag in cmd:
                if flag.startswith("--") and flag not in help_text:
                    raise RuntimeError(f"Missing router option {flag}")
        else:
            prepare_server_args(cmd[3:])


def _ready(processes, folder, deadline):
    pending = set(processes)
    while pending and time.monotonic() < deadline:
        for role, process in processes.items():
            if process.poll() is not None:
                tail = (folder / f"{role}.log").read_bytes()[-2500:].decode(errors="replace")
                raise RuntimeError(f"{role} exited ({process.returncode})\n{tail}")
            if role in pending:
                try:
                    path = "/readyz" if role == "router" else "/health"
                    with urlopen(URL[role] + path, timeout=4) as response:
                        if response.status == 200:
                            pending.remove(role)
                            print("Ready", role, flush=True)
                except OSError:
                    pass
        if pending:
            time.sleep(1)
    if pending:
        raise TimeoutError(f"SGLang readiness timed out for {sorted(pending)}")


def _resolved(role, mode):
    with urlopen(URL[role] + "/server_info", timeout=15) as response:
        raw = json.load(response)
    required = dict(disable_radix_cache=True, tp_size=1, speculative_adaptive=False,
                    enable_deterministic_inference=True, attention_backend="flashinfer",
                    language_only=role in ("P", "PD"), enable_mm_global_cache=False,
                    enable_prefix_mm_cache=False)
    required.update(CHAIN if mode == "B" else {"speculative_algorithm": None})
    if role == "D":
        required["disaggregation_decode_retraction_backup"] = "cpu_tensor"
    # ServerInfo may omit None fields.
    for key, value in required.items():
        if raw.get(key) != value:
            raise ValueError(f"{role} resolved {key}={raw.get(key)}, expected {value}")
    keep = ["version", "dtype", "disable_overlap_schedule",
            "disable_prefill_cuda_graph", "disable_decode_cuda_graph", "chunked_prefill_size",
            "mm_preprocess_cache_size_mb", "disaggregation_mode", "disaggregation_transfer_backend",
            "encoder_transfer_backend", "speculative_draft_model_path", "random_seed"]
    return {key: raw.get(key) for key in (*required, *keep)}


@contextmanager
def serve(mode, target_path, draft_path, run_dir, deadline, topology="EPD", probe=False):
    folder = Path(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    devices = mapping(topology, os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2"))
    workers = {}
    commands = {}

    def launch(role):
        cmd = command(role, mode, target_path, draft_path)
        commands[role] = cmd
        env = dict(os.environ, **WORKER_ENV, CUDA_VISIBLE_DEVICES=devices.get(role, ""),
                   SPECEPD_TARGET_PROBE="1" if probe and role in ("D", "PD") else "0",
                   SPECEPD_EVENTS=str(folder.absolute() / f"{role}.jsonl"))
        with open(folder / f"{role}.log", "ab") as log:
            log.write((json.dumps(cmd) + "\n").encode())
            log.flush()
            workers[role] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                             env=env, start_new_session=True)
        print("Launched", role, "GPU", devices.get(role, "none"), flush=True)

    try:
        for role in devices:
            launch(role)
        _ready(workers, folder, min(deadline, time.monotonic() + 360))
        resolved = {r: _resolved(r, mode) for r in devices if r != "E"}
        if topology == "EPD":
            launch("router")
            _ready(workers, folder, min(deadline, time.monotonic() + 60))
        metadata = dict(mapping=devices, resolved=resolved, commands=commands,
                        encoder_batch_limit=int(WORKER_ENV["SGLANG_ENCODER_MAX_BATCH_SIZE"]),
                        encoder_health_interval_s=float(WORKER_ENV["SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL"]))
        (folder / "workers.json").write_text(json.dumps(metadata, indent=2))
        yield URL["router" if topology == "EPD" else "PD"]
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for proc in reversed(workers.values()):
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
            stop = time.monotonic() + 5
            for proc in workers.values():
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=max(0, stop - time.monotonic()))


def profile(run_dir, start, end):
    """Aggregate event spans by actual live batch. Called after the completion clock."""
    time.sleep(0.12)  # Let the asynchronous CUDA event writers drain outside timing.
    folder = Path(run_dir)
    info = json.loads((folder / "workers.json").read_text())
    info.pop("commands")
    info["observed_uuids"] = {}
    encodes, peak, timings, features = [], {}, {}, []
    drafts = verifies = local = 0
    for role in info["mapping"]:
        path = folder / f"{role}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if not start <= row["t"] <= end or row["phase"] == "target_probe":
                continue
            phase = row["phase"]
            if "device" in row and row["device"] != 0:
                raise ValueError(f"Unexpected local device in {role}")
            if row.get("uuid"):
                info["observed_uuids"][role] = row["uuid"]
            if "peak_mib" in row:
                peak[role] = max(row["peak_mib"], peak.get(role, 0))
            if phase == "encode":
                if role == "E":
                    encodes.append(row)
                else:
                    local += 1
                    continue
            if role in ("D", "PD"):
                drafts += phase == "draft"
                verifies += phase == "verify"
            if "features" in row and row["features"] not in features:
                features.append(row["features"])
            by_batch = timings.setdefault(phase, {})
            by_batch.setdefault(str(row["n"]), []).append(row["ms"])
    for by_batch in timings.values():
        for bs, samples in by_batch.items():
            by_batch[bs] = dict(n=len(samples), median=median(samples), mean=fmean(samples))
    encodes.sort(key=lambda x: x["gpu_ms"])
    gaps, busy, last = [], 0, None
    for row in encodes:
        begin = row["gpu_ms"]
        if last is not None and begin > last:
            gaps.append(begin - last)
        finish = begin + row["ms"]
        busy += max(0, finish - max(begin, last or 0))
        last = max(last or 0, finish)
    return dict(**info, encoder_calls=len(encodes), encoder_images=sum(r["n"] for r in encodes),
                local_image_calls=local, draft_calls=drafts, verify_calls=verifies,
                encoder_busy_fraction=busy / (1000 * (end - start)) if encodes else None,
                gaps_ms=gaps, timings_ms=timings, features=features, peak_allocated_mib=peak)
