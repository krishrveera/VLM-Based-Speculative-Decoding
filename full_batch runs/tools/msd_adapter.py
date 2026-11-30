"""Request-isolated, unmodified pinned MSD Qwen proposal algorithm.

The historical Qwen evaluator uses flat target positions through its custom
decoder. This adapter intentionally uses the campaign's common HF mRoPE target
engine, so historical batch-one output identity is not asserted. Proposal heads,
visual feature replacement, and tree construction remain the pinned algorithm.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType

import torch

from drafter_adapter import UPSTREAM_COMMIT, _checkpoint_state, _strict_load


# Pinned MSD reads a module-global mode flag in its forward. All instances must
# share the lock, including when they are attached to distinct target models.
_MSD_LOCK = threading.RLock()
_ROTARY_FIELDS = ("inv_freq", "original_inv_freq", "max_seq_len_cached", "attention_scaling")


def _upstream_msd_classes(root):
    root = Path(root).resolve(strict=True)
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"MMSpec revision {commit} != required {UPSTREAM_COMMIT}")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "method/msd"], check=True)
    package = "_specvlm_mmspec_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(root / "method")]
        sys.modules[package] = module
    # msd/__init__.py eagerly imports a complete target-model wrapper using
    # absolute `method.*` imports. Import the verified draft modules directly;
    # this adapter already owns a target and does not use that wrapper at all.
    subpackage = f"{package}.msd"
    if subpackage not in sys.modules:
        module = ModuleType(subpackage)
        module.__path__ = [str(root / "method" / "msd")]
        sys.modules[subpackage] = module
    model = importlib.import_module(f"{package}.msd.cnets")
    config = importlib.import_module(f"{package}.msd.configs")
    utils = importlib.import_module(f"{package}.msd.utils")
    return model.Model, config.Qwen2VLConfig, utils.temp_cache


class MSDDrafterAdapter:
    """One shared Qwen draft decoder; independent KV and rotary state per request."""

    method = "msd"

    def __init__(self, target_model, checkpoint_path, upstream_root, *, config_path=None,
                 total_tokens=59, depth=5, top_k=10, threshold=1.0):
        if top_k < 1 or depth < 0 or not 2 <= total_tokens <= 1 + top_k + depth * top_k**2:
            raise ValueError("Invalid MSD draft tree budget/depth/top_k")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        if (getattr(target_model.config, "vision_start_token_id", None),
            getattr(target_model.config, "image_token_id", None)) != (151652, 151655):
            raise ValueError("Pinned MSD hardcodes Qwen vision_start=151652 and image=151655")
        Model, Config, self._mode = _upstream_msd_classes(upstream_root)
        checkpoint_path = Path(checkpoint_path).resolve(strict=True)
        directory = checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent
        config_path = Path(config_path) if config_path is not None else directory / "config.json"
        config_path = config_path.resolve(strict=True)
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        required = {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "intermediate_size", "rope_scaling"}
        if raw.get("model_type") != "qwen2_vl" or not required <= raw.keys():
            raise ValueError("MSD requires the explicit Qwen2VL draft architecture config")
        config = Config.from_dict(raw)
        self.head = target_model.get_output_embeddings()
        if self.head is None or tuple(self.head.weight.shape) != (config.vocab_size, config.hidden_size):
            raise ValueError("MSD hidden/vocabulary dimensions do not match target lm_head")
        if top_k > config.vocab_size:
            raise ValueError("top_k exceeds MSD vocabulary")
        state, weight_path = _checkpoint_state(checkpoint_path)
        self.spec_layer = Model(config, load_emb=False, bias=raw.get("bias", True),
                                total_tokens=total_tokens, depth=depth, top_k=top_k,
                                threshold=threshold, train_embed=False, decouple=False)
        _strict_load(self.spec_layer, state, self.method)
        del state
        self.spec_layer.to(device=self.head.weight.device, dtype=self.head.weight.dtype).eval()
        self.spec_layer.init_tree()
        self._rotary = [module for module in self.spec_layer.modules()
                        if all(hasattr(module, key) for key in _ROTARY_FIELDS)]
        self._initial_rotary = self._capture_rotary()
        self._states = {}
        self.metadata = {
            "upstream_commit": UPSTREAM_COMMIT, "method": self.method,
            "checkpoint_path": str(weight_path), "config_path": str(config_path),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "total_tokens": total_tokens, "depth": depth, "top_k": top_k, "threshold": threshold,
            "proposal_algorithm": "unmodified_pinned_msd_cnets_topK_genrate",
            "visual_mode": "temp_cache.use_msd_true_scoped_to_proposal",
            "drafting_policy": "sequential_per_request_shared_weights",
            "checkpoint_loading": "strict_no_missing_or_unexpected_keys",
            "request_state": ["stable_kv", "rotary_buffers", "previous_full_length"],
            "historical_target_difference": (
                "Pinned MSD custom target uses flat sequence positions; this campaign uses the shared "
                "HF target with per-request image mRoPE. Historical batch-one output identity is not asserted."),
        }
        self.reset()

    def _capture_rotary(self):
        return [tuple(getattr(module, key) for key in _ROTARY_FIELDS) for module in self._rotary]

    def _restore_rotary(self, saved):
        for module, values in zip(self._rotary, saved):
            for key, value in zip(_ROTARY_FIELDS, values):
                setattr(module, key, value)

    def _clear_loaded(self):
        self.spec_layer.reset()
        self.spec_layer.reset_kv()
        self._restore_rotary(self._initial_rotary)

    def reset(self):
        with _MSD_LOCK:
            self._states.clear()
            self._clear_loaded()

    def release(self, request_id):
        with _MSD_LOCK:
            self._states.pop(request_id, None)

    @torch.inference_mode()
    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        if hidden.ndim != 3 or hidden.shape[0] != 1 or full_ids.ndim != 2 or full_ids.shape[0] != 1:
            raise ValueError("Each MSD proposal requires exactly one unpadded request")
        if hidden.device != self.head.weight.device or hidden.dtype != self.head.weight.dtype:
            raise ValueError("MSD hidden state must match target head device and dtype")
        with _MSD_LOCK:
            previous = self._states.get(request_id)
            previous_length = 1 if previous is None else previous["full_length"]
            if hidden.shape[1] < 1 or hidden.shape[1] != full_ids.shape[1] - previous_length:
                raise ValueError("Hidden state length does not match newly committed request tokens")
            if previous is not None and (inputs_embeds is not None or image_mask is not None):
                raise ValueError("Vision embeddings/image mask are only supplied on prefill")
            if previous is None:
                self._validate_prefill(hidden, full_ids, inputs_embeds, image_mask)
            saved_mode = self._mode.use_msd
            self._mode.use_msd = True
            self.spec_layer.stable_kv = None if previous is None else previous["stable_kv"]
            self.spec_layer.tree_mask = None
            self._restore_rotary(self._initial_rotary if previous is None else previous["rotary"])
            try:
                result = self.spec_layer.topK_genrate(
                    hidden, full_ids, self.head, None, inputs_embeds=inputs_embeds)
                self._states[request_id] = {
                    "stable_kv": self.spec_layer.stable_kv, "rotary": self._capture_rotary(),
                    "full_length": full_ids.shape[1],
                }
                return result
            except Exception:
                self._states.pop(request_id, None)
                raise
            finally:
                self._mode.use_msd = saved_mode
                self._clear_loaded()

    @staticmethod
    def _validate_prefill(hidden, full_ids, embeds, image_mask):
        prompt = full_ids[:, :-1]
        expected_mask = prompt == 151655
        if embeds is not None and embeds.shape != hidden.shape:
            raise ValueError("Merged prefill embeddings must align with target hidden states")
        if image_mask is not None and (image_mask.shape != prompt.shape or not torch.equal(image_mask, expected_mask)):
            raise ValueError("Image mask does not align with the request's Qwen image tokens")
        starts = (prompt[0] == 151652).nonzero().flatten().tolist()
        visual = expected_mask[0].nonzero().flatten().tolist()
        if len(starts) > 1:
            raise ValueError("Pinned MSD supports one image span per request")
        if visual and (embeds is None or len(starts) != 1 or
                       visual != list(range(starts[0] + 1, starts[0] + 1 + len(visual)))):
            raise ValueError("MSD requires merged embeddings for one contiguous Qwen image span")
