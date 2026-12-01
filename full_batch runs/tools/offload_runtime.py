"""Diagnostic-only decoder weight residency and exact forward observations.

This module is never imported by the benchmark engines. It does not change an
operation's dtype or shape, offload KV state, or choose a smaller request batch.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from contextlib import contextmanager
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_witness(value):
    import torch
    cpu = value.detach().to("cpu").contiguous()
    return {"shape": list(value.shape), "stride": list(value.stride()),
            "dtype": str(value.dtype), "device": str(value.device),
            "numel": value.numel(),
            "sha256": hashlib.sha256(cpu.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
            "all_finite": bool(torch.isfinite(cpu).all())}


def layer_indices(indices, count):
    result = list(indices)
    if (not result or len(result) != len(set(result)) or result != sorted(result)
            or any(type(i) is not int or i < 2 or i >= count for i in result)):
        raise ValueError("Select unique sorted decoder layers >=2 within the model")
    return result


def _cache_pairs(cache):
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    if isinstance(cache, (tuple, list)):
        return list(cache)
    raise ValueError("Unsupported cache representation in forward calibration")


class ForwardWitness:
    """Hash inputs, logits and every K/V layer immediately after each call."""

    def __init__(self, model):
        self.model, self.calls, self.pending = model, [], None
        self.handles = []

    def __enter__(self):
        def before(module, args, kwargs):
            import torch
            if self.pending is not None:
                raise ValueError("Overlapping model calls are not supported")
            self.pending = {key: tensor_witness(value) for key, value in kwargs.items()
                            if isinstance(value, torch.Tensor)}
            if args:
                raise ValueError("Reference engine must use named target inputs")

        def after(module, args, kwargs, output):
            if self.pending is None or output.past_key_values is None:
                raise ValueError("Missing target input/cache calibration evidence")
            self.calls.append({"inputs": self.pending, "logits": tensor_witness(output.logits),
                               "cache": [[tensor_witness(k), tensor_witness(v)]
                                         for k, v in _cache_pairs(output.past_key_values)]})
            self.pending = None

        self.handles = [self.model.register_forward_pre_hook(before, with_kwargs=True),
                        self.model.register_forward_hook(after, with_kwargs=True)]
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending = None


class DecoderWeightOffload:
    """Materialize selected complete decoder blocks on one execution device.

    The diagnostic driver requires cuda:0. An explicit CPU device is supported
    here only so hook lifecycle and parameter preservation can be unit tested.
    No target-wide dispatch hook is installed: vision, embedding and output
    modules retain their original device, as do cache tensors and activations.
    """

    def __init__(self, model, indices, execution_device="cuda:0"):
        import accelerate
        import accelerate.big_modeling
        import accelerate.hooks
        import torch
        if accelerate.__version__ != "1.6.0":
            raise ValueError("The reference requires pinned Accelerate 1.6.0")
        self.model = model
        self.device = torch.device(execution_device)
        self.indices = layer_indices(indices, len(model.model.layers))
        self.backing, self.calls, self.failures, self.installed = {}, {}, [], False
        self.phases, self.active_phase = [], None
        self.names = {i: f"model.layers.{i}" for i in self.indices}
        selected = tuple(name + "." for name in self.names.values())
        self.resident_names = [name for name, _ in model.named_parameters()
                               if not name.startswith(selected)]
        self.policy = {"schema_version": 1, "kind": "decoder_weight_cpu_offload_v1",
                       "execution_device": str(self.device), "compute_dtype": "torch.float32",
                       "offload_buffers": False, "materialization": "complete_decoder_block",
                       "phase_policy": "batch_offloaded_serial_resident_v1",
                       "decoder_layer_indices": self.indices,
                       "decoder_layer_count": len(model.model.layers),
                       "accelerate_version": accelerate.__version__,
                       "accelerate_sources": {
                           "hooks.py": file_hash(inspect.getfile(accelerate.hooks)),
                           "big_modeling.py": file_hash(inspect.getfile(accelerate.big_modeling))},
                       "runtime_source_sha256": file_hash(__file__),
                       "resident_parameter_names": self.resident_names, "cpu_backing_weights": {}}
        for i in self.indices:
            block = model.model.layers[i]
            state = {name: value.detach().to("cpu", copy=True)
                     for name, value in block.state_dict().items()}
            if any(value.dtype != torch.float32 for value in state.values()):
                raise ValueError("Offloaded target weights must all be FP32")
            self.backing[i] = state
            self.policy["cpu_backing_weights"][self.names[i]] = {
                name: tensor_witness(value) for name, value in state.items()}
            self.calls[self.names[i]] = {"calls": 0, "offloaded_after_calls": 0,
                                        "input_shapes": [], "output_shapes": [],
                                        "parameters_checked": len(list(block.named_parameters()))}
        self.assert_resident_parameters()

    def phase_checks(self):
        """Verify transition devices and exact weights, outside target execution."""
        self.assert_resident_parameters()
        unchanged = all(tensor_witness(value) == self.policy["cpu_backing_weights"][self.names[i]][name]
                        for i, state in self.backing.items() for name, value in state.items())
        devices, dtypes = set(), set()
        exact = True
        for i in self.indices:
            for name, value in self.model.model.layers[i].state_dict().items():
                devices.add(str(value.device))
                dtypes.add(str(value.dtype))
                if self.installed:
                    exact &= value.device.type == "meta"
                else:
                    observed = tensor_witness(value)
                    expected = self.policy["cpu_backing_weights"][self.names[i]][name]
                    exact &= observed == {**expected, "device": str(self.device)}
        result = {"resident_parameters_checked": len(self.resident_names),
                  "cpu_backing_weights_unchanged": unchanged,
                  "selected_parameter_devices": sorted(devices),
                  "selected_parameter_dtypes": sorted(dtypes),
                  "selected_weight_bytes_verified": bool(exact and unchanged)}
        if not result["selected_weight_bytes_verified"]:
            raise ValueError("Offload phase transition changed selected weights or residency")
        return result

    @contextmanager
    def phase(self, scope, method, label, mode):
        if self.active_phase is not None or mode not in {"offloaded", "resident"}:
            raise ValueError("Overlapping or unknown offload phase")
        if mode == "offloaded" and not self.installed:
            self.install()
        elif mode == "resident" and self.installed:
            self.restore()
        entry = {"scope": scope, "method": method, "label": label, "mode": mode,
                 "target_calls": 0, "status": "running",
                 "weight_manifest_sha256": hashlib.sha256(json.dumps(
                     self.policy["cpu_backing_weights"], sort_keys=True, separators=(",", ":")
                 ).encode()).hexdigest(),
                 "start_layer_calls": {name: item["calls"] for name, item in self.calls.items()},
                 "entry_checks": self.phase_checks()}
        self.phases.append(entry)
        self.active_phase = entry

        def target_before(module, args, kwargs):
            self.assert_resident_parameters()
            entry["target_calls"] += 1

        handle = self.model.register_forward_pre_hook(target_before, with_kwargs=True)
        try:
            yield entry
            entry["exit_checks"] = self.phase_checks()
            entry["status"] = "completed"
        except BaseException as error:
            entry.update(status="failed", error=str(error))
            self.failures.append(f"{scope}: {error}")
            raise
        finally:
            handle.remove()
            entry["end_layer_calls"] = {name: item["calls"] for name, item in self.calls.items()}
            self.active_phase = None

    def assert_resident_parameters(self):
        import torch
        parameters = dict(self.model.named_parameters())
        for name in self.resident_names:
            value = parameters[name]
            if value.device != self.device or value.dtype != torch.float32:
                raise ValueError(f"Resident parameter moved or changed precision: {name}")
        if next(self.model.parameters()).device != self.device:
            raise ValueError("First-parameter device no longer represents CUDA execution")
        if (self.model.get_input_embeddings().weight.device != self.device
                or self.model.get_output_embeddings().weight.device != self.device):
            raise ValueError("Target embeddings and output head must remain resident")

    def install(self):
        from accelerate import cpu_offload
        from accelerate.hooks import ModelHook, add_hook_to_module
        import torch
        if self.installed:
            raise ValueError("Decoder offload is already installed")
        owner = self

        class CheckMaterialized(ModelHook):
            def __init__(self, index):
                self.index = index

            def pre_forward(self, module, *args, **kwargs):
                expected = owner.backing[self.index]
                try:
                    for name, value in module.named_parameters():
                        backing = expected[name]
                        if (value.device != owner.device or value.dtype != torch.float32
                                or value.shape != backing.shape or value.stride() != backing.stride()):
                            raise ValueError(f"Materialized parameter mismatch: {owner.names[self.index]}.{name}")
                    hidden = args[0] if args else kwargs.get("hidden_states")
                    if hidden is None or hidden.device != owner.device or hidden.dtype != torch.float32:
                        raise ValueError("Decoder inputs changed device or FP32 precision")
                    cache = kwargs.get("past_key_value")
                    if cache is not None:
                        for pair in _cache_pairs(cache):
                            for tensor in pair:
                                if tensor.numel() and (tensor.device != owner.device or tensor.dtype != torch.float32):
                                    raise ValueError("KV state was offloaded or changed precision")
                    item = owner.calls[owner.names[self.index]]
                    item["calls"] += 1
                    shape = list(hidden.shape)
                    if shape not in item["input_shapes"]:
                        item["input_shapes"].append(shape)
                except BaseException as error:
                    owner.failures.append(str(error))
                    raise
                return args, kwargs

            def post_forward(self, module, output):
                try:
                    if any(value.device.type != "meta" for value in module.parameters()):
                        raise ValueError("Decoder weights remained resident after offload hook")
                    hidden = output[0] if isinstance(output, (tuple, list)) else output
                    if hidden.device != owner.device or hidden.dtype != torch.float32:
                        raise ValueError("Decoder outputs changed device or FP32 precision")
                    item = owner.calls[owner.names[self.index]]
                    item["offloaded_after_calls"] += 1
                    shape = list(hidden.shape)
                    if shape not in item["output_shapes"]:
                        item["output_shapes"].append(shape)
                except BaseException as error:
                    owner.failures.append(str(error))
                    raise
                return output

        for i in self.indices:
            block = self.model.model.layers[i]
            cpu_offload(block, execution_device=self.device, offload_buffers=False,
                        state_dict=self.backing[i], preload_module_classes=[type(block).__name__])
            add_hook_to_module(block, CheckMaterialized(i), append=True)
        self.installed = True
        self.assert_resident_parameters()
        return self

    def report(self, check_weights=False):
        self.assert_resident_parameters()
        unchanged = None
        if check_weights:
            unchanged = all(tensor_witness(value) == self.policy["cpu_backing_weights"][self.names[i]][name]
                            for i, state in self.backing.items() for name, value in state.items())
            if not unchanged:
                self.failures.append("CPU backing weights changed during the diagnostic")
        return {"passed": not self.failures and all(item["calls"] > 0 and item["calls"] == item["offloaded_after_calls"]
                                                    for item in self.calls.values()),
                "resident_parameters_checked": len(self.resident_names),
                "cpu_backing_weights_unchanged": unchanged,
                "layers": self.calls, "phases": self.phases, "failures": self.failures.copy()}

    def restore(self):
        """Restore only after releasing inference outputs; not an OOM handler."""
        from accelerate.hooks import remove_hook_from_module
        for i in self.indices:
            remove_hook_from_module(self.model.model.layers[i], recurse=True)
        self.installed = False
        self.assert_resident_parameters()
