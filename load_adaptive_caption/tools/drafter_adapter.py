"""Request-isolated wrappers around the pinned MMSpec proposal algorithms.

Drafting is sequential across requests; target verification is batched by
``tree_engine``. No target model, tokenizer, checkpoint, or code is downloaded
here. The caller supplies an already-loaded target and immutable local assets.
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


UPSTREAM_COMMIT = "290486861eabd746075ca776adb66175636c1fc0"
METHOD_MODULES = {"eagle": "cnets", "eagle2": "cnets", "vispec": "cnets_ours"}
ROTARY_FIELDS = ("inv_freq", "cos_cached", "sin_cached", "max_seq_len_cached")


def _upstream_model_class(root: Path, method: str):
    """Import only verified local source, without polluting the ``method`` package."""
    root = root.resolve(strict=True)
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"MMSpec revision {commit} != required {UPSTREAM_COMMIT}")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", f"method/{method}"],
        check=True,
    )
    package = "_specvlm_mmspec_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(root / "method")]
        sys.modules[package] = module
    module = importlib.import_module(f"{package}.{method}.{METHOD_MODULES[method]}")
    config_module = importlib.import_module(f"{package}.{method}.configs")
    return module.Model, config_module.EConfig


def _checkpoint_state(path: Path):
    """Load one explicit local upstream-format checkpoint, failing on ambiguity."""
    path = Path(path)
    if path.is_dir():
        candidates = [path / name for name in ("pytorch_model.bin", "model.safetensors")]
        candidates = [candidate for candidate in candidates if candidate.is_file()]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one pytorch_model.bin/model.safetensors in {path}; "
                "pass the intended weight file explicitly if both exist"
            )
        path = candidates[0]
    # HF snapshot filenames are symlinks into extensionless blobs/<digest>.
    # Select the format from the logical filename before resolving its storage.
    is_safetensors = path.suffix == ".safetensors"
    path = path.resolve(strict=True)
    if is_safetensors:
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError("Expected a flat tensor state dict, as saved by MMSpec")
    return state, path


def _strict_load(layer, state, method):
    """Never allow the upstream loader's silent random/mismatched parameters."""
    ignored = []
    expected = layer.state_dict()
    if method in {"eagle", "eagle2"} and "weight" in state:
        # Pinned eagle/spec_model.py:231-233 and eagle2/spec_model.py:228-230
        # discard this unused key before loading. It need not equal embeddings:
        # training separately registers a frozen output head with Accelerator,
        # whose state dict has a bare weight when training exports are merged.
        # Validate only this known extra tensor's format, then strictly validate
        # every real model key below. Never substitute it for a missing embedding.
        bare = state["weight"]
        embedding = expected.get("embed_tokens.weight")
        if (embedding is None or bare.shape != embedding.shape
                or not torch.is_floating_point(bare)):
            raise ValueError("EAGLE unused bare weight must have vocabulary-by-hidden shape and floating dtype")
        state = dict(state)
        del state["weight"]
        ignored.append("weight: unused bare weight discarded per pinned upstream")
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    shapes = {
        key: {"checkpoint": list(state[key].shape), "expected": list(expected[key].shape)}
        for key in expected.keys() & state.keys()
        if state[key].shape != expected[key].shape
    }
    if missing or unexpected or shapes:
        raise ValueError(
            "Drafter checkpoint architecture mismatch: "
            + json.dumps({"missing": missing, "unexpected": unexpected, "shapes": shapes})
        )
    layer.load_state_dict(state, strict=True)
    return ignored


class UpstreamDrafterAdapter:
    """One shared drafter with independent KV, image, and rotary state per request.

    ``method`` is ``eagle`` (EAGLE-1), ``eagle2``, or ``vispec``. EAGLE-3 is never
    silently substituted. EAGLE-2 uses its own confidence-pruned upstream tree.
    ``checkpoint_path`` is a local directory or weight file. ``config_path`` may
    explicitly identify a separately staged, pinned config; otherwise the
    checkpoint's config.json is mandatory. There are no missing-key exceptions;
    the documented unused EAGLE bare ``weight`` key is discarded as in pinned
    upstream after checking its vocabulary-by-hidden shape and floating dtype.

    The topK algorithm is called unchanged. The mutable fields audited at the
    pinned revision are stable_kv, last_img_hidden (ViSpec), and tree_mask. The
    last is scratch state cleared between calls. Rotary caches are also isolated:
    dynamic NTK scaling changes inv_freq when a request exceeds its cached size.
    We save tensor references, since upstream replaces these buffers and builds
    KV with torch.cat; it does not overwrite saved tensor contents in place.
    """

    def __init__(
        self,
        method: str,
        target_model,
        checkpoint_path,
        upstream_root,
        *,
        config_path=None,
        total_tokens: int = 30,
        depth: int = 3,
        top_k: int = 8,
        threshold: float | None = None,
        num_q: int = 2,
    ):
        if method not in METHOD_MODULES:
            raise ValueError(f"Unsupported upstream drafter: {method}")
        # The published Qwen evaluation script uses 0.3 for EAGLE-2, activating
        # confidence pruning; its generic SpecModel default of 1.0 disables it.
        if threshold is None:
            threshold = 0.3 if method == "eagle2" else 1.0
        if top_k < 1 or depth < 0 or not 2 <= total_tokens <= 1 + top_k + depth * top_k**2:
            raise ValueError("Invalid draft tree budget/depth/top_k")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.method = method
        self.depth = depth
        # Pinned topK_genrate reads spec_layer.total_tokens (nodes, root
        # excluded) on every call and keeps that many best-scoring nodes out of
        # top_k + depth * top_k**2 candidates.
        self.default_tree_nodes = total_tokens - 1
        self.tree_node_capacity = top_k + depth * top_k**2
        Model, Config = _upstream_model_class(Path(upstream_root), method)
        # Keep the snapshot filename/config parent even for an explicit symlink.
        checkpoint_path = Path(checkpoint_path).absolute()
        directory = checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent
        config_path = Path(config_path) if config_path is not None else directory / "config.json"
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
        required = {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "intermediate_size"}
        if not required <= raw_config.keys():
            raise ValueError(f"Drafter config is missing architecture fields: {sorted(required - raw_config.keys())}")
        config = Config.from_dict(raw_config)
        if hasattr(target_model, "get_output_embeddings"):
            self.head = target_model.get_output_embeddings()
        else:
            self.head = target_model.lm_head
        if self.head is None or tuple(self.head.weight.shape) != (config.vocab_size, config.hidden_size):
            raise ValueError("Drafter hidden/vocabulary dimensions do not match the target lm_head")
        if top_k > config.vocab_size:
            raise ValueError("top_k exceeds drafter vocabulary")
        state, weight_path = _checkpoint_state(checkpoint_path)
        if method in {"eagle", "eagle2"} and any(key.startswith("midlayer.") for key in state):
            raise ValueError("EAGLE-3 checkpoint cannot be used as EAGLE-1/EAGLE-2")
        kwargs = dict(
            bias=raw_config.get("bias", True), total_tokens=total_tokens,
            depth=depth, top_k=top_k, threshold=threshold,
        )
        if method == "vispec":
            kwargs["num_q"] = num_q
        # load_emb stays False: embeddings must be in the pinned drafter weights.
        self.spec_layer = Model(config, **kwargs)
        ignored_keys = _strict_load(self.spec_layer, state, method)
        del state
        self.spec_layer.to(device=self.head.weight.device, dtype=self.head.weight.dtype).eval()
        self.spec_layer.init_tree()
        self._rotary = [
            module for module in self.spec_layer.modules()
            if all(hasattr(module, field) for field in ROTARY_FIELDS)
        ]
        self._initial_rotary = self._capture_rotary()
        self._states = {}
        self._lock = threading.Lock()
        self.metadata = {
            "upstream_commit": UPSTREAM_COMMIT, "method": method,
            "checkpoint_path": str(weight_path), "config_path": str(config_path.resolve()),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "total_tokens": total_tokens, "depth": depth, "top_k": top_k,
            "threshold": threshold, "num_q": num_q if method == "vispec" else None,
            "drafting_policy": "sequential_per_request_shared_weights",
            "checkpoint_loading": "strict_except_documented_upstream_unused_keys",
            "ignored_checkpoint_keys": ignored_keys,
            "request_state": ["stable_kv", "last_img_hidden", "rotary_buffers"],
        }
        self.reset()

    def _capture_rotary(self):
        return [tuple(getattr(module, field) for field in ROTARY_FIELDS) for module in self._rotary]

    def _restore_rotary(self, values):
        for module, saved in zip(self._rotary, values):
            for field, value in zip(ROTARY_FIELDS, saved):
                setattr(module, field, value)

    def _clear_loaded_request(self):
        self.spec_layer.stable_kv = None
        self.spec_layer.tree_mask = None
        if self.method == "vispec":
            self.spec_layer.last_img_hidden = None
        self._restore_rotary(self._initial_rotary)

    def set_tree_nodes(self, nodes: int):
        """Set draft nodes per proposal (root excluded) for subsequent calls.

        Used by load-adaptive budgeting; proposal code is unchanged and keeps
        the `nodes` highest cumulative-score candidates.
        """
        if isinstance(nodes, bool) or not isinstance(nodes, int):
            raise TypeError("nodes must be an int")
        if not 1 <= nodes <= self.tree_node_capacity:
            raise ValueError(f"nodes must be in [1, {self.tree_node_capacity}]")
        self.spec_layer.total_tokens = nodes

    def tree_nodes(self) -> int:
        return int(self.spec_layer.total_tokens)

    def reset(self):
        """Discard all request state at a cohort/turn boundary."""
        with self._lock:
            self._states.clear()
            self._clear_loaded_request()

    def release(self, request_id):
        """Release completed request KV/image buffers immediately."""
        with self._lock:
            self._states.pop(request_id, None)

    @torch.inference_mode()
    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        """Return upstream (tokens, retrieve_indices, tree_mask, position_ids).

        First call: unpadded prefill hidden/embeddings and prompt + first target
        token. Later: selected target hidden states for root + accepted children,
        and full prompt/output IDs including the next pending target token.
        """
        if hidden.ndim != 3 or hidden.shape[0] != 1 or full_ids.ndim != 2 or full_ids.shape[0] != 1:
            raise ValueError("Each drafter call must contain exactly one unpadded request")
        if hidden.device != self.head.weight.device or hidden.dtype != self.head.weight.dtype:
            raise ValueError("Drafter hidden state must match the shared target head device and dtype")
        if self.method == "vispec" and any(
            full_ids.shape[1] - 1 + self.depth > saved[-1] for saved in self._initial_rotary
        ):
            # Unlike EAGLE, this pinned ViSpec forward never extends rotary tables.
            raise ValueError("Request plus draft depth exceeds pinned ViSpec rotary cache capacity")
        with self._lock:
            previous = self._states.get(request_id)
            previous_length = 1 if previous is None else previous["full_length"]
            if hidden.shape[1] != full_ids.shape[1] - previous_length:
                raise ValueError("Hidden state length does not match newly committed request tokens")
            if previous is not None and (inputs_embeds is not None or image_mask is not None):
                raise ValueError("Vision embeddings/image mask are only supplied on request prefill")
            if inputs_embeds is not None and inputs_embeds.shape != hidden.shape:
                raise ValueError("Prefill embeddings and hidden states must have matching shapes")
            if image_mask is not None and tuple(image_mask.shape) != tuple(hidden.shape[:2]):
                raise ValueError("Image mask must align with the unpadded prefill prompt")
            self.spec_layer.stable_kv = None if previous is None else previous["stable_kv"]
            self.spec_layer.tree_mask = None
            if self.method == "vispec":
                self.spec_layer.last_img_hidden = None if previous is None else previous["last_img_hidden"]
            self._restore_rotary(self._initial_rotary if previous is None else previous["rotary"])
            try:
                result = self.spec_layer.topK_genrate(
                    hidden, full_ids, self.head, None,
                    inputs_embeds=inputs_embeds, image_mask=image_mask,
                )
                self._states[request_id] = {
                    "stable_kv": self.spec_layer.stable_kv,
                    "last_img_hidden": getattr(self.spec_layer, "last_img_hidden", None),
                    "rotary": self._capture_rotary(), "full_length": full_ids.shape[1],
                }
                return result
            except Exception:
                # A failed proposal cannot leave a partially updated cache reusable.
                self._states.pop(request_id, None)
                raise
            finally:
                self._clear_loaded_request()
