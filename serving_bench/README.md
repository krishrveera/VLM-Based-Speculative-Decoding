# Speculative decoding for Qwen2.5-VL under realistic serving

Production-engine benchmark for the proposal's Q1 (load) and Q2 (image resolution, task type),
plus the MMSpec research-code setting at two resolutions. One NVIDIA A100-40GB, GCP spot VM,
Dec 10-12, 2026. A full record of what was run, problems found and fixes is in `RUN_LOG.md`.

## Results

- `report/tables.md`: every table (Q1, per-task, Q2, open-loop goodput, repeats, SGLang,
  research code, same method across settings). Rebuild: `python report_tables.py results_a100/results report/tables.md`
- `figures/`: PNG + PDF figures. Rebuild: `python figures.py results_a100/results figures`
- `results_a100/results/<engine>/<method>/<resolution>/<mode>_<load>_<subset>_r<rep>.json`: raw per-request
  records (timings, token counts, text) for 110 vLLM and 20 SGLang runs; `results/history.json` is the fixed
  multi-turn history. `results_a100/MMSpec_res/results/`: research-code outputs and summaries.

## Setup

- Engines: vLLM 0.35.0, SGLang 1.0.0 (torch 2.14, CUDA 13), in separate environments pinned by
  `requirements-vllm.txt` and `requirements-sglang.txt`. Research code: MMSpec commit `2904868`,
  torch 2.7.0, transformers 4.51.3 (`../mmspec_repro/requirements.txt`). Target: Qwen2.5-VL-7B-Instruct (revision `cc594898`), bf16, greedy,
  up to 1,024 new tokens.
- Workload: MMSpec test split, 600 questions, 723 turns; images resized once to fixed visual-token budgets
  (`prep_workload.py`): default 256-1280, low ~256, high ~1280, xhigh ~4096.
- Load: closed loop with 1-32 concurrent users; open loop with Poisson arrivals at 0.5-8 requests/s.
  SLO for goodput: TTFT <= 2 s and TPOT <= 60 ms.

## Code

| File | Purpose |
|---|---|
| `prep_workload.py` | Build workloads at each resolution |
| `client.py` | Streaming load generator (closed/open loop), records per-request timings and engine metrics |
| `run_matrix.py` | Starts one server per engine/method, runs all cells, resumable |
| `run_research.sh` | MMSpec research-code runs at low/high resolution on a copy of the repo |
| `run_everything.sh`, `autoresume.sh`, `post_extra.sh`, `watchdog.sh` | Run order and spot-preemption recovery |
| `setup_vm.sh`, `validate.py`, `pull_results.sh` | VM setup, harness check, result download |
| `analyze.py`, `report_tables.py`, `figures.py` | Analysis, tables, figures |

The SGLang image-input patch for the EAGLE-1 draft is `../engine_smoke/patch_sglang_eagle1.py`.
