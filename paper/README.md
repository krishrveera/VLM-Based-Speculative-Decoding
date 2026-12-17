# When Does Speculative Decoding Pay Off in Vision–Language Model Serving?

[Read the paper](main.pdf) · [Submission copy](../deliverables/T13_SLLM_Final_Paper.pdf) · [LaTeX source](main.tex)

The two PDFs are identical. The manuscript uses the included IEEEtran class and bibliography style. Run the following from the repository root to rebuild the paper with the checked-in vector graphics. The published copy was compiled with Tectonic 0.17.0.

```sh
cd paper
tectonic main.tex
```

## Reproduce the figures and additional measurements

Run these commands from the repository root using Python 3.10 or later. The measurements use the Python standard library. Regenerating the figures also requires NumPy and Matplotlib. The figures were drawn with Matplotlib 3.10.1; the versions pinned in the root `requirements.txt` (Matplotlib 3.11.2, NumPy 2.5.5) redraw them with the same content.

```sh
python paper/measurements.py
python paper/figures.py
```

Neither script launches an inference job or requires a GPU. Recompile after changing figures. The numeric figure inputs come from the following records.

| Paper material | Source |
| --- | --- |
| Table I | Reported speedups from MMSpec and the cited papers; the last column summarizes our own results |
| Figures 1, 3, 4 and Tables III–IV | [Serving traces](../serving_bench/results_a100/results/) and [metric definitions](../serving_bench/analyze.py) |
| Figure 2 | Schematic of the inputs to one ordinary or speculative target forward |
| Table V | [Image-size and task breakdowns](../serving_bench/report/tables.md) |
| Table VI | [MMSpec single-request audit](../mmspec_repro/analysis/l4_test_600/) |
| Figure 5 and Table VII | [Static batch measurements](../full_batch%20runs/campaigns/insomnia-20261130/verified-results-20261201T200033Z.csv) |
| Table VIII | [Tree-sizing results](../load_adaptive_caption/runs/summary.json) |
| Table IX | [Three-GPU SGLang measurements](../epd%20disaggregation/runs/specepd-1216-r3/summary.md) |
| Figure 6 | [Dispatcher](../epd%20disaggregation/custom_schedule.py) and [remote head](../epd%20disaggregation/custom_model.py) |
| Figure 7 and Table X | [Three-GPU PyTorch timing records](../epd%20disaggregation/runs/specepd-custom-two/pilot.json) and [decision audit](../epd%20disaggregation/runs/specepd-custom-two/audit.json) |

The latency-budget sweep reuses the same 400 requests at eight arrivals per second. The script checks that every method received the same scheduled requests and that rescoring at 2 s and 60 ms reproduces the original goodput. The drafting break-even calculation uses unrounded workload times and throughput ratios. It holds all other costs and output counts fixed.
