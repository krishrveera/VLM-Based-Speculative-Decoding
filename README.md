# VLMSpec

Speculative decoding for vision-language models at scale.

Completed: the full 600-question MMSpec ([arXiv:2603.14989](https://arxiv.org/abs/2603.14989)) Qwen2.5-VL-7B batch-size-1 reproduction on an NVIDIA L4. See [results and reproduction instructions](mmspec_repro/README.md).

Real multi-request GPU benchmarks, validation evidence, capacity limits, and reproducible Slurm tooling live in [full_batch runs](full_batch%20runs/README.md). See the [results and interpretation](full_batch%20runs/RESULTS.md) for the NVIDIA RTX A6000 campaign at batch sizes 1, 2, 4, 8, 16, and 32.
