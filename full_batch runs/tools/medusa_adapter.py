"""Pinned MMSpec Medusa heads and proposal tree, with strict local loading.

This calls cnets_medusa.topK_genrate unchanged: three residual hidden-state
heads, the target lm_head, cumulative-score beam expansion, and a fixed final
node budget. It does not substitute a generic Cartesian Medusa tree policy.
The published Qwen checkpoint uses pytorch_model_fsdp.bin with flat tensor keys.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
from types import ModuleType

import torch

from drafter_adapter import UPSTREAM_COMMIT, _strict_load


def _upstream_medusa_classes(root):
    root = Path(root).resolve(strict=True)
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"MMSpec revision {commit} != required {UPSTREAM_COMMIT}")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "method/medusa"], check=True)
    package = "_specvlm_mmspec_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(root / "method")]
        sys.modules[package] = module
    module = importlib.import_module(f"{package}.medusa.cnets_medusa")
    config_module = importlib.import_module(f"{package}.medusa.configs")
    return module.Model, config_module.EConfig


def _medusa_checkpoint(path):
    """Resolve a root/state_19 checkpoint and merge numbered safetensor shards."""
    # Preserve logical snapshot filenames: HF blob symlink targets have no suffix.
    # This also keeps sibling shards and config.json rooted in the snapshot.
    path = Path(path).absolute()
    if path.is_dir():
        roots = [path, path / "state_19"]
        available = [(root, [root / name for name in (
            "pytorch_model.bin", "pytorch_model_fsdp.bin", "model.safetensors")
            if (root / name).is_file()]) for root in roots]
        available = [(root, files) for root, files in available if files]
        if len(available) != 1 or len(available[0][1]) != 1:
            raise ValueError("Expected one unambiguous Medusa checkpoint in root or state_19; pass an explicit weight file")
        path = available[0][1][0]
    if path.suffix not in {".bin", ".safetensors"}:
        raise ValueError("Medusa weights must be a .bin or .safetensors file")
    paths = [path]
    if path.name == "model.safetensors":
        numbered = {}
        for candidate in path.parent.glob("model_*.safetensors"):
            match = re.fullmatch(r"model_(\d+)\.safetensors", candidate.name)
            if match:
                numbered[int(match.group(1))] = candidate
        if numbered and sorted(numbered) != list(range(1, max(numbered) + 1)):
            raise ValueError("Numbered Medusa safetensor shards must be contiguous from model_1")
        paths.extend(numbered[index] for index in sorted(numbered))
    state = {}
    for weight in paths:
        if weight.suffix == ".safetensors":
            from safetensors.torch import load_file
            shard = load_file(str(weight), device="cpu")
        else:
            shard = torch.load(weight, map_location="cpu", weights_only=True)
        if not isinstance(shard, dict) or not shard or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in shard.items()
        ):
            raise ValueError("Expected a flat tensor state dict, as saved by MMSpec")
        overlap = state.keys() & shard.keys()
        if overlap:
            raise ValueError(f"Duplicate tensors across Medusa shards: {sorted(overlap)}")
        state.update(shard)
    return state, paths


class MedusaDrafterAdapter:
    """Stateless Medusa heads with request-local feedback-length validation."""

    method = "medusa"

    def __init__(self, target_model, checkpoint_path, upstream_root, *, config_path=None,
                 total_tokens=30, depth=3, top_k=8, threshold=1.0):
        if top_k < 1 or depth < 0 or not 2 <= total_tokens <= 1 + top_k + 2 * top_k**2:
            raise ValueError("Invalid tree budget: pinned Medusa has exactly three heads")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        Model, Config = _upstream_medusa_classes(upstream_root)
        state, weights = _medusa_checkpoint(checkpoint_path)
        if config_path is None:
            config_path = weights[0].parent / "config.json"
            if not config_path.is_file() and weights[0].parent.name == "state_19":
                config_path = weights[0].parent.parent / "config.json"
        config_path = Path(config_path).resolve(strict=True)
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not {"hidden_size", "vocab_size"} <= raw.keys():
            raise ValueError("Medusa config must specify hidden_size and vocab_size")
        config = Config.from_dict(raw)
        self.head = target_model.get_output_embeddings()
        if self.head is None or tuple(self.head.weight.shape) != (config.vocab_size, config.hidden_size):
            raise ValueError("Medusa hidden/vocabulary dimensions do not match the target lm_head")
        if top_k > config.vocab_size:
            raise ValueError("top_k exceeds Medusa vocabulary")
        self.spec_layer = Model(config, load_emb=False, bias=raw.get("bias", True),
                                total_tokens=total_tokens, depth=depth, top_k=top_k, threshold=threshold)
        _strict_load(self.spec_layer, state, self.method)
        del state
        self.spec_layer.to(device=self.head.weight.device, dtype=self.head.weight.dtype).eval()
        self.spec_layer.init_tree()
        self._lengths = {}
        self._lock = threading.Lock()
        self.metadata = {
            "upstream_commit": UPSTREAM_COMMIT, "method": self.method,
            "checkpoint_paths": [str(weight) for weight in weights],
            "config_path": str(config_path), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "total_tokens": total_tokens, "depth_argument": depth, "top_k": top_k, "threshold": threshold,
            "head_count": 3, "residual_layers_per_head": 1,
            "proposal_algorithm": "pinned_cnets_medusa_topK_genrate",
            "drafting_policy": "sequential_per_request_shared_stateless_heads",
            "checkpoint_loading": "strict_no_missing_or_unexpected_keys",
            "request_state": ["previous_full_length_only"],
        }
        self.reset()

    def reset(self):
        with self._lock:
            self._lengths.clear()
            self.spec_layer.reset()
            self.spec_layer.reset_kv()

    def release(self, request_id):
        with self._lock:
            self._lengths.pop(request_id, None)

    @torch.inference_mode()
    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        if hidden.ndim != 3 or hidden.shape[0] != 1 or full_ids.ndim != 2 or full_ids.shape[0] != 1:
            raise ValueError("Each Medusa proposal requires one unpadded request")
        if hidden.device != self.head.weight.device or hidden.dtype != self.head.weight.dtype:
            raise ValueError("Medusa hidden state must match the target head device and dtype")
        with self._lock:
            previous = self._lengths.get(request_id)
            if hidden.shape[1] < 1 or hidden.shape[1] != full_ids.shape[1] - (1 if previous is None else previous):
                raise ValueError("Hidden state length does not match newly committed request tokens")
            if previous is not None and (inputs_embeds is not None or image_mask is not None):
                raise ValueError("Vision embeddings/image mask are only supplied on request prefill")
            if inputs_embeds is not None and inputs_embeds.shape != hidden.shape:
                raise ValueError("Prefill embeddings and hidden states must have matching shapes")
            if image_mask is not None and image_mask.shape != hidden.shape[:2]:
                raise ValueError("Image mask must align with the unpadded prefill prompt")
            try:
                result = self.spec_layer.topK_genrate(
                    hidden, full_ids, self.head, None, inputs_embeds=inputs_embeds, image_mask=image_mask)
                self._lengths[request_id] = full_ids.shape[1]
                return result
            except Exception:
                self._lengths.pop(request_id, None)
                raise
            finally:
                self.spec_layer.reset()
                self.spec_layer.reset_kv()
