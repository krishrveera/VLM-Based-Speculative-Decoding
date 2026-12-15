"""Load generator for speculative-decoding serving benchmarks on Qwen2.5-VL.

Backends
  vllm    OpenAI-compatible /v1/chat/completions, streamed (images as base64 data URLs)
  sglang  native /generate, streamed, with the prompt rendered by the HF chat template

Load patterns
  closed  C simulated users; each runs whole sessions (all turns of a question)
          back to back, so about C requests are always in flight
  open    single-turn requests arrive as a Poisson process at a fixed rate

Follow-up turns replay a fixed conversation history (answers from a reference
run) so every method sees identical prompts; --self-history makes the
reference run itself.

usage (closed): python client.py --backend vllm --url http://localhost:8000 \
    --workload workload_default.json --mode closed --concurrency 8 --out run.json
"""
import argparse
import asyncio
import base64
import json
import random
import subprocess
import threading
import time

import aiohttp

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SYSTEM = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions."
)
WARMUP_Q = "What is the main object in this image? Answer in one word."
GAUGES = {
    "vllm": ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc"),
    "sglang": ("sglang:num_running_reqs", "sglang:num_queue_reqs", "sglang:token_usage"),
}


def parse_prom(text):
    """Prometheus text -> {metric name: summed value over label sets}."""
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            name_labels, value = line.rsplit(" ", 1)
            name = name_labels.split("{", 1)[0]
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


class Sampler:
    """Samples engine gauges (every 1 s) and GPU memory (every 2 s) during a run."""

    def __init__(self, url, backend):
        self.url, self.names = url, GAUGES[backend]
        self.series, self.gpu = [], []
        self._stop = threading.Event()

    async def run(self, http, t0):
        while not self._stop.is_set():
            try:
                async with http.get(f"{self.url}/metrics") as r:
                    m = parse_prom(await r.text())
                self.series.append([round(time.perf_counter() - t0, 2)] + [m.get(n) for n in self.names])
            except Exception:
                pass
            await asyncio.sleep(1.0)

    def gpu_thread(self, t0):
        while not self._stop.is_set():
            try:
                used = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                ).stdout.strip().splitlines()[0]
                self.gpu.append([round(time.perf_counter() - t0, 2), float(used)])
            except Exception:
                pass
            self._stop.wait(2.0)

    def stop(self):
        self._stop.set()


async def scrape(http, url):
    try:
        async with http.get(f"{url}/metrics") as r:
            return parse_prom(await r.text())
    except Exception:
        return {}


class Runner:
    def __init__(self, args, sessions, history):
        self.a = args
        self.sessions = {s["id"]: s for s in sessions}
        self.history = history  # {session id: [answer turn 1, answer turn 2, ...]}
        self.images = {}
        self.records = []
        self.processor = None
        if args.backend == "sglang":
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(MODEL)

    def image_url(self, path):
        if path not in self.images:
            with open(path, "rb") as f:
                self.images[path] = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        return self.images[path]

    def messages(self, s, turn, answers):
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}]
        for k in range(turn + 1):
            content = [{"type": "text", "text": s["turns"][k]}]
            if k == 0:
                image = (
                    {"type": "image_url", "image_url": {"url": self.image_url(s["image"])}}
                    if self.a.backend == "vllm"
                    else {"type": "image"}
                )
                content = [image] + content
            msgs.append({"role": "user", "content": content})
            if k < turn:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": answers[k]}]})
        return msgs

    async def request(self, http, s, turn, answers, tag):
        rec = {"id": s["id"], "turn": turn, "task": s["task"], "tag": tag}
        msgs = self.messages(s, turn, answers)
        if self.a.backend == "vllm":
            url = f"{self.a.url}/v1/chat/completions"
            payload = {
                "model": MODEL,
                "messages": msgs,
                "max_tokens": self.a.max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True, "continuous_usage_stats": False},
            }
        else:
            url = f"{self.a.url}/generate"
            prompt = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            payload = {
                "text": prompt,
                "image_data": self.image_url(s["image"]),
                "sampling_params": {"temperature": 0.0, "max_new_tokens": self.a.max_tokens},
                "stream": True,
            }
        times, text, meta = [], "", {}
        t0 = time.perf_counter()
        rec["start"] = t0 - self.t_run0
        try:
            async with http.post(url, json=payload) as resp:
                if resp.status != 200:
                    rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                    return rec
                async for raw in resp.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    obj = json.loads(data)
                    now = time.perf_counter() - t0
                    if self.a.backend == "vllm":
                        if obj.get("usage"):
                            meta.update(obj["usage"])
                        for ch in obj.get("choices") or []:
                            piece = (ch.get("delta") or {}).get("content")
                            if piece:
                                times.append(now)
                                text += piece
                            if ch.get("finish_reason"):
                                meta["finish_reason"] = ch["finish_reason"]
                    else:
                        new = obj.get("text", "")
                        if new:
                            grown = new if new.startswith(text) else text + new  # cumulative or incremental
                            if len(grown) > len(text):
                                times.append(now)
                                text = grown
                        meta.update(obj.get("meta_info") or {})
        except Exception as e:  # keep the run going; the record carries the failure
            rec["error"] = repr(e)[:300]
            return rec
        end = time.perf_counter() - t0
        n_out = meta.get("completion_tokens")
        rec.update(
            e2e=end,
            ttft=times[0] if times else None,
            n_out=n_out,
            n_in=meta.get("prompt_tokens"),
            finish=str(meta.get("finish_reason")),
            spec_verify_ct=meta.get("spec_verify_ct"),
            chunks=len(times),
            tpot=(end - times[0]) / (n_out - 1) if times and n_out and n_out > 1 else None,
            itl=[round(b - a, 4) for a, b in zip(times, times[1:])] if self.a.keep_itl else None,
            text=text,
        )
        return rec

    async def session(self, http, s, tag):
        answers = list(self.history.get(s["id"], [])) if not self.a.self_history else []
        for turn in range(len(s["turns"])):
            rec = await self.request(http, s, turn, answers, tag)
            self.records.append(rec)
            if self.a.self_history:
                answers.append(rec.get("text", ""))

    async def closed(self, http, order):
        queue = list(order)
        self.dispatch_end = None

        async def user():
            while queue:
                s = self.sessions[queue.pop(0)]
                if not queue and self.dispatch_end is None:
                    self.dispatch_end = time.perf_counter() - self.t_run0
                await self.session(http, s, "run")

        await asyncio.gather(*(user() for _ in range(self.a.concurrency)))

    async def open(self, http, order):
        # every turn is an independent request with its fixed history
        reqs = [(sid, t) for sid in order for t in range(len(self.sessions[sid]["turns"]))]
        reqs = reqs[: self.a.num_requests] if self.a.num_requests else reqs
        rng = random.Random(self.a.seed + 1)
        arrivals, t = [], 0.0
        for _ in reqs:
            t += rng.expovariate(self.a.rate)
            arrivals.append(t)

        async def fire(at, sid, turn):
            await asyncio.sleep(max(0.0, at - (time.perf_counter() - self.t_run0)))
            rec = await self.request(http, self.sessions[sid], turn, self.history.get(sid, []), "run")
            rec["scheduled"] = at
            self.records.append(rec)

        await asyncio.gather(*(fire(at, sid, t) for at, (sid, t) in zip(arrivals, reqs)))
        self.dispatch_end = arrivals[-1] if arrivals else None

    async def main(self):
        order = list(self.sessions)
        random.Random(self.a.seed).shuffle(order)
        if self.a.num_sessions:
            order = order[: self.a.num_sessions]
        timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
        conn = aiohttp.TCPConnector(limit=0)
        async with aiohttp.ClientSession(timeout=timeout, connector=conn) as http:
            # warm-up: a few first turns from sessions outside the measured order prefix
            self.t_run0 = time.perf_counter()
            # warm-up on workload images with a generic one-word question, so warm-up answers
            # cannot seed any cross-request drafter state with answers to measured questions
            warm = [self.sessions[sid] for sid in order[-self.a.warmup:]] if self.a.warmup else []
            for s in warm:
                await self.request(http, dict(s, turns=[WARMUP_Q]), 0, [], "warmup")
            # start every measured run from an empty prompt cache, so earlier runs on the
            # same server (same prompts and images) cannot make later ones look faster
            reset = "/reset_prefix_cache" if self.a.backend == "vllm" else "/flush_cache"
            try:
                async with http.post(f"{self.a.url}{reset}") as r:
                    self.cache_reset = r.status
            except Exception as e:
                self.cache_reset = repr(e)[:100]
            before = await scrape(http, self.a.url)
            sampler = Sampler(self.a.url, self.a.backend)
            self.t_run0 = time.perf_counter()
            gpu = threading.Thread(target=sampler.gpu_thread, args=(self.t_run0,), daemon=True)
            gpu.start()
            sample_task = asyncio.create_task(sampler.run(http, self.t_run0))
            if self.a.mode == "closed":
                await self.closed(http, order)
            else:
                await self.open(http, order)
            makespan = time.perf_counter() - self.t_run0
            sampler.stop()
            await sample_task
            after = await scrape(http, self.a.url)
        delta = {k: after[k] - before.get(k, 0.0) for k in after if k.endswith("_total")}
        return {
            "meta": {k: v for k, v in vars(self.a).items()},
            "cache_reset_status": self.cache_reset,
            "makespan": makespan,
            "dispatch_end": self.dispatch_end,
            "metrics_delta": delta,
            "gauges": {"names": list(GAUGES[self.a.backend]), "series": sampler.series},
            "gpu_mem_mib": sampler.gpu,
            "records": self.records,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vllm", "sglang"], required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--num-sessions", type=int, default=0)
    ap.add_argument("--num-requests", type=int, default=0)
    ap.add_argument("--history", default="")
    ap.add_argument("--self-history", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-itl", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sessions = json.load(open(args.workload))
    history = json.load(open(args.history)) if args.history else {}
    result = asyncio.run(Runner(args, sessions, history).main())
    with open(args.out, "w") as f:
        json.dump(result, f)
    recs = [r for r in result["records"] if "error" not in r]
    toks = sum(r["n_out"] or 0 for r in recs)
    print(f"{args.label} done: {len(recs)}/{len(result['records'])} ok, {toks} tokens, "
          f"{result['makespan']:.1f}s, {toks / result['makespan']:.1f} tok/s")


if __name__ == "__main__":
    main()
