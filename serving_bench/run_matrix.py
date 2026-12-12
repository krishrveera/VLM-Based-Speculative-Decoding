"""Run the serving benchmark: one engine server per (engine, method), all of its cells.

Finished cells are skipped, so the script can be rerun after a spot preemption.
Order: reference baseline (also produces the fixed multi-turn history), Q1 core
sweep for every method, then resolution (Q2), Poisson arrivals, repeats, SGLang.

usage: python run_matrix.py --root ~/bench [--only BLOCK_PREFIX]
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

HOME = os.path.expanduser("~")
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
HF_HOME = "/mnt/old/home/krishrveera/.cache/huggingface"
C13 = f"{HOME}/venv-sgl/lib/python3.12/site-packages/nvidia/cu13"
EAGLE1_SGL = f"{HOME}/smoke/drafts/eagle1-sglang"

VLLM_SPEC = {
    "baseline": None,
    "eagle3": {"method": "eagle3", "model": "Rayzl/qwen2.5-vl-7b-eagle3-sgl", "num_speculative_tokens": 3},
    "ngram": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4, "prompt_lookup_min": 2},
    "suffix": {"method": "suffix"},
    # Qwen2.5-0.5B-Instruct with its embedding table zero-padded from 151,936 to 152,064 rows to
    # match the target's vocab_size (same tokenizer; vLLM requires equal sizes). Greedy output is
    # unchanged and the padding rows never win (logit 0 vs ~18 for real tokens).
    "draft_text": {"method": "draft_model", "model": f"{HOME}/bench/drafts/qwen2.5-0.5b-instruct-vocab152064",
                   "num_speculative_tokens": 5},
}
SGL_SPEC = {
    "baseline": [],
    "eagle1": ["--speculative-algorithm", "EAGLE", "--speculative-draft-model-path", EAGLE1_SGL,
               "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
               "--speculative-num-draft-tokens", "4"],
    "eagle3_tree": ["--speculative-algorithm", "EAGLE3", "--speculative-draft-model-path",
                    "Rayzl/qwen2.5-vl-7b-eagle3-sgl", "--speculative-num-steps", "4",
                    "--speculative-eagle-topk", "6", "--speculative-num-draft-tokens", "24"],
    "ngram": ["--speculative-algorithm", "NGRAM"],
}
# Methods whose drafter keeps state across requests (a global suffix tree / n-gram trie built
# from earlier answers). Clearing the prompt cache does not clear it, so these get a fresh
# server for every cell; otherwise a cell could look up answers to the same questions from
# the previous cell.
STATEFUL = {("vllm", "suffix"), ("sglang", "ngram")}
CONCURRENCY = [1, 4, 8, 16, 32]
RATES = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]  # 6 and 8 added: the baseline did not saturate by 4 req/s
PORT = {"vllm": 8000, "sglang": 30000}


def cell(engine, method, res="default", mode="closed", c=1, rate=None, rep=1, subset="all", self_hist=False):
    load = f"c{c}" if mode == "closed" else f"rate{rate}"
    return {"engine": engine, "method": method, "res": res, "mode": mode, "c": c, "rate": rate,
            "rep": rep, "subset": subset, "self_history": self_hist,
            "name": f"{engine}/{method}/{res}/{mode}_{load}_{subset}_r{rep}"}


def plan():
    vm = list(VLLM_SPEC)
    blocks = []
    # 1. baseline Q1: reference run (self history, C=1, produces history.json) then C=4..32
    base = [cell("vllm", "baseline", c=1, self_hist=True)]
    base += [cell("vllm", "baseline", c=c) for c in CONCURRENCY[1:]]
    blocks.append(("A-vllm-baseline-q1", "vllm", "baseline", base))
    # 2. Q1 core sweep for every speculative method
    for m in vm[1:]:
        blocks.append((f"B-vllm-{m}-q1", "vllm", m, [cell("vllm", m, c=c) for c in CONCURRENCY]))
    # 3. Q2 resolution, Poisson arrivals and repeats: baseline first, then every method
    for m in vm:
        cells = [cell("vllm", m, res=r, c=c, subset="half") for r in ("low", "high", "xhigh") for c in (1, 32)]
        cells += [cell("vllm", m, mode="open", rate=q, subset="open400") for q in RATES]
        cells += [cell("vllm", m, c=c, rep=k) for k in (2, 3) for c in (16, 32)]
        blocks.append((f"C-vllm-{m}-q2", "vllm", m, cells))
    # 4. second engine
    for m in SGL_SPEC:
        blocks.append((f"D-sglang-{m}", "sglang", m, [cell("sglang", m, c=c) for c in CONCURRENCY]))
    return blocks


class Server:
    def __init__(self, engine, method, log):
        self.engine, self.method, self.log = engine, method, log
        self.url = f"http://localhost:{PORT[engine]}"
        env = dict(os.environ, HF_HOME=HF_HOME)
        if engine == "vllm":
            cmd = [f"{HOME}/venv-vllm/bin/vllm", "serve", MODEL, "--port", "8000", "--dtype", "bfloat16",
                   "--max-model-len", "8192", "--gpu-memory-utilization", "0.85",
                   "--limit-mm-per-prompt", '{"image": 1}', "--max-num-seqs", "64", "--seed", "0",
                   "--mm-processor-kwargs", '{"min_pixels": 3136, "max_pixels": 12845056}']
            if VLLM_SPEC[method]:
                cmd += ["--speculative-config", json.dumps(VLLM_SPEC[method])]
            env.update(VLLM_SERVER_DEV_MODE="1", PATH=f"{HOME}/venv-vllm/bin:" + env["PATH"])
        else:
            mem = "0.7" if method == "eagle3_tree" else "0.8"
            cmd = [f"{HOME}/venv-sgl/bin/python", "-m", "sglang.launch_server", "--model-path", MODEL,
                   "--port", "30000", "--dtype", "bfloat16", "--context-length", "8192",
                   "--mem-fraction-static", mem, "--max-running-requests", "64", "--random-seed", "0"]
            cmd += SGL_SPEC[method]
            env.update(PATH=f"{HOME}/venv-sgl/bin:{C13}/bin:" + env["PATH"], CUDA_HOME=C13)
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)

    def ready(self, timeout=1500):
        t0 = time.time()
        path = "/health" if self.engine == "vllm" else "/health_generate"
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(self.url + path, timeout=30) as r:
                    if r.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(10)
        return False

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=60)
        except Exception:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:
                pass
        for _ in range(30):  # wait until the GPU is free again
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.strip()
            if used and float(used.splitlines()[0]) < 1500:
                return
            time.sleep(5)


def workload_path(root, res, subset):
    base = f"{root}/workloads/workload_{res}.json"
    if subset == "all":
        return base
    out = f"{root}/workloads/workload_{res}_{subset}.json"
    if not os.path.exists(out):
        sessions = json.load(open(base))
        by_task = {}
        for s in sessions:
            by_task.setdefault(s["task"], []).append(s)
        keep = []
        for task in sorted(by_task):  # deterministic per-task halves
            ss = sorted(by_task[task], key=lambda s: s["id"])
            keep += ss[: (len(ss) + 1) // 2] if subset == "half" else ss
        json.dump(keep, open(out, "w"))
    return out


def run_cell(root, c, url, status):
    out = f"{root}/results/{c['name']}.json"
    if os.path.exists(out):
        return True
    os.makedirs(os.path.dirname(out), exist_ok=True)
    py = f"{HOME}/venv-vllm/bin/python" if c["engine"] == "vllm" else f"{HOME}/venv-sgl/bin/python"
    cmd = [py, f"{root}/code/client.py", "--backend", c["engine"], "--url", url,
           "--workload", workload_path(root, c["res"], c["subset"]), "--mode", c["mode"],
           "--concurrency", str(c["c"]), "--label", c["name"], "--out", out + ".tmp"]
    if c["mode"] == "open":
        cmd += ["--rate", str(c["rate"]), "--num-requests", "400"]
    if c["self_history"]:
        cmd += ["--self-history"]
    else:
        cmd += ["--history", f"{root}/results/history.json"]
    log = f"{root}/logs/{c['name'].replace('/', '_')}.log"
    t0 = time.time()
    rc = subprocess.call(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                         env=dict(os.environ, HF_HOME=HF_HOME))
    if rc == 0 and os.path.exists(out + ".tmp"):
        os.replace(out + ".tmp", out)
    status(f"{c['name']} rc={rc} {time.time() - t0:.0f}s")
    if rc == 0 and c["self_history"]:
        make_history(root, out)
    return rc == 0


def make_history(root, ref_path):
    recs = json.load(open(ref_path))["records"]
    hist = {}
    for r in sorted((r for r in recs if r.get("tag") == "run"), key=lambda r: (r["id"], r["turn"])):
        hist.setdefault(r["id"], []).append(r.get("text", ""))
    json.dump(hist, open(f"{root}/results/history.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    root = args.root
    os.makedirs(f"{root}/logs", exist_ok=True)

    def status(msg):
        line = f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(f"{root}/status.txt", "a") as f:
            f.write(line + "\n")

    for name, engine, method, cells in plan():
        if args.only and not name.startswith(args.only):
            continue
        todo = [c for c in cells if not os.path.exists(f"{root}/results/{c['name']}.json")]
        if not todo:
            continue
        makes_history = any(c["self_history"] for c in todo)  # the reference run creates it
        if not makes_history and not os.path.exists(f"{root}/results/history.json"):
            status(f"SKIP {name}: no history.json yet")
            continue
        status(f"BLOCK {name}: {len(todo)} cells, starting server")
        for attempt in (1, 2):
            server = Server(engine, method, f"{root}/logs/server_{name}.log")
            if not server.ready():
                status(f"SERVER_FAILED {name} attempt {attempt}")
                server.stop()
                continue
            status(f"SERVER_READY {name}")
            used = 0
            for c in todo:
                if os.path.exists(f"{root}/results/{c['name']}.json"):
                    continue
                if (engine, method) in STATEFUL and used:
                    server.stop()  # cold drafter state for every cell
                    server = Server(engine, method, f"{root}/logs/server_{name}.log")
                    if not server.ready():
                        status(f"SERVER_FAILED {name} (fresh restart)")
                        break
                    status(f"SERVER_FRESH {name}")
                if not server.alive():
                    status(f"SERVER_DIED {name}")
                    break
                run_cell(root, c, server.url, status)
                used += 1
            server.stop()
            if all(os.path.exists(f"{root}/results/{c['name']}.json") for c in todo):
                break
        status(f"END {name}")
    status("ALL_DONE")


if __name__ == "__main__":
    sys.exit(main())
