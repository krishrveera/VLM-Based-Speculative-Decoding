"""Quick harness validation before the full matrix (about 15 minutes of GPU time).

Starts each server through run_matrix.Server, runs a few client cells into
~/bench/validate/, and prints the checks: request errors, prompt tokens vs. the
workload's visual tokens, cache reset status, achieved concurrency, acceptance.
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.expanduser("~/bench/code"))
import run_matrix as rm  # noqa: E402

ROOT = os.path.expanduser("~/bench")
OUT = f"{ROOT}/validate"
os.makedirs(OUT, exist_ok=True)
WL = f"{ROOT}/workloads/workload_default.json"
VISUAL = {s["id"]: s["visual_tokens"] for s in json.load(open(WL))}


def client(engine, url, label, extra):
    py = f"{rm.HOME}/venv-vllm/bin/python" if engine == "vllm" else f"{rm.HOME}/venv-sgl/bin/python"
    out = f"{OUT}/{label}.json"
    cmd = [py, f"{ROOT}/code/client.py", "--backend", engine, "--url", url, "--workload", WL,
           "--self-history", "--label", label, "--out", out] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, HF_HOME=rm.HF_HOME))
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
    if not os.path.exists(out):
        return
    run = json.load(open(out))
    recs = [x for x in run["records"] if x.get("tag") == "run"]
    errs = [x for x in recs if "error" in x]
    first = [x for x in recs if x["turn"] == 0 and "error" not in x]
    gap = [x["n_in"] - VISUAL[x["id"]] for x in first if x.get("n_in")]
    running = [row[1] for row in run["gauges"]["series"] if row[1] is not None]
    d = run["metrics_delta"]
    print(f"  {label}: {len(recs)} requests, {len(errs)} errors {errs[0]['error'][:200] if errs else ''}")
    print(f"  cache_reset={run.get('cache_reset_status')}  text tokens beyond visual (first turns): "
          f"min {min(gap) if gap else None} max {max(gap) if gap else None}")
    print(f"  running gauge mean {sum(running) / len(running) if running else None}  "
          f"ttft {[round(x['ttft'], 2) for x in first[:4]]}  chunks/tokens "
          f"{sum(x['chunks'] for x in first)}/{sum(x['n_out'] for x in first)}")
    spec = {k: v for k, v in d.items() if "spec" in k}
    print(f"  spec counters: {spec}")
    print(f"  sample answer: {first[0]['text'][:150]!r}" if first else "  no answers")


def serve(engine, method, cells):
    print(f"=== {engine} {method}")
    s = rm.Server(engine, method, f"{OUT}/server_{engine}_{method}.log")
    if not s.ready(timeout=1200):
        print("  SERVER FAILED; last log lines:")
        print("".join(open(f"{OUT}/server_{engine}_{method}.log").readlines()[-15:]))
        s.stop()
        return
    for label, extra in cells:
        client(engine, s.url, label, extra)
    s.stop()


if __name__ == "__main__":
    which = sys.argv[1:] or ["vllm-baseline", "vllm-draft_text", "sglang-baseline"]
    if "vllm-baseline" in which:
        serve("vllm", "baseline", [("vllm_base_c1", ["--concurrency", "1", "--num-sessions", "8"]),
                                   ("vllm_base_c8", ["--concurrency", "8", "--num-sessions", "24"])])
    if "vllm-draft_text" in which:
        serve("vllm", "draft_text", [("vllm_draft_c1", ["--concurrency", "1", "--num-sessions", "6"])])
    if "vllm-eagle3" in which:
        serve("vllm", "eagle3", [("vllm_eagle3_c1", ["--concurrency", "1", "--num-sessions", "6"])])
    if "sglang-baseline" in which:
        serve("sglang", "baseline", [("sgl_base_c1", ["--concurrency", "1", "--num-sessions", "6"])])
    if "sglang-eagle1" in which:
        serve("sglang", "eagle1", [("sgl_eagle1_c1", ["--concurrency", "1", "--num-sessions", "6"])])
