"""Explicit runtime settings shared by measured cells and numerical witnesses."""
import os


def backend_flags(torch):
    result = {"float32_matmul_precision": torch.get_float32_matmul_precision(),
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    for name, owner in (("cuda_matmul", torch.backends.cuda.matmul), ("cudnn", torch.backends.cudnn)):
        for field in ("allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction",
                      "allow_fp16_accumulation", "deterministic", "benchmark"):
            if hasattr(owner, field):
                result[f"{name}.{field}"] = getattr(owner, field)
    for name in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        if hasattr(torch.backends.cuda, name):
            result[name] = getattr(torch.backends.cuda, name)()
    return result


def configure_allocated_cpu_threads(torch, environ=None):
    environ = os.environ if environ is None else environ
    if not environ.get("SLURM_JOB_ID"):
        return
    count = int(environ["SLURM_CPUS_PER_TASK"])
    if count < 1:
        raise ValueError("Slurm must allocate a positive CPU count")
    if torch.get_num_threads() != count:
        torch.set_num_threads(count)
    # Host core counts vary across nodes of the same GPU type. Set this before
    # loading the model so otherwise equivalent cells use the same CPU policy.
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
