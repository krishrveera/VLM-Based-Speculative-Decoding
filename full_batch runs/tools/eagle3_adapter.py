"""Pinned MMSpec EAGLE-3 drafter, including its historical feature convention.

The benchmark intentionally preserves hs[0:3] features, image zeroing, and the
checkpoint's own draft head/vocabulary mapping. It does not replace these with
features from another EAGLE-3 implementation to improve historical acceptance.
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

from drafter_adapter import (
    ROTARY_FIELDS, UPSTREAM_COMMIT, UpstreamDrafterAdapter,
    _checkpoint_state, _strict_load,
)


def _eagle3_classes(root):
    root = Path(root).resolve(strict=True)
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"MMSpec revision {commit} != required {UPSTREAM_COMMIT}")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "method/eagle3"],
        check=True,
    )
    package = "_specvlm_mmspec_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(root / "method")]
        sys.modules[package] = module
    module = importlib.import_module(f"{package}.eagle3.cnets")
    config = importlib.import_module(f"{package}.eagle3.configs")
    return module.Model, config.EConfig


def eagle3_features(hs0, hs1, hs2, input_ids, image_token_id):
    """MMSpec features: merged embeddings, layer-0 output, layer-1 output.

    For the 28-layer target these are exactly output.hidden_states[0:3]. They
    must come from the same forward/query order before selecting accepted paths.
    Image positions have all three feature blocks zeroed by the pinned wrapper.
    """
    if hs0.shape != hs1.shape or hs0.shape != hs2.shape or hs0.ndim != 3:
        raise ValueError("EAGLE-3 requires three aligned target hidden-state tensors")
    if tuple(input_ids.shape) != tuple(hs0.shape[:2]):
        raise ValueError("EAGLE-3 input IDs must align with feature query positions")
    hidden = torch.cat((hs0, hs1, hs2), dim=-1)
    if image_token_id is not None:
        hidden.masked_fill_((input_ids == image_token_id).unsqueeze(-1), 0)
    return hidden


def _normalize_keys(state):
    """Apply only the pinned wrapper's names, rejecting ambiguous collisions."""
    result, renamed = {}, {}
    for original, tensor in state.items():
        name = original
        if name.startswith("module."):
            name = name[len("module."):]
        if name.startswith("model."):
            name = name[len("model."):]
        if name.startswith("layers.0."):
            name = "midlayer." + name[len("layers.0."):]
        if name in result:
            raise ValueError(f"EAGLE-3 checkpoint aliases collide at {name}")
        result[name] = tensor
        if name != original:
            renamed[original] = name
    return result, renamed


class Eagle3DrafterAdapter(UpstreamDrafterAdapter):
    """State isolation from the shared adapter; EAGLE-3 loading/proposals intact.

    Target hooks must supply ``eagle3_features(...)`` as ``hidden``. The published
    checkpoint omits frozen embed_tokens.weight; reuse the already loaded target
    embedding, matching upstream load_emb=True without loading another target.
    Every other tensor (including d2t, t2d, and the draft head) is mandatory.
    """

    target_feature_mode = "eagle3_first_three"

    def __init__(
        self, target_model, checkpoint_path, upstream_root, *, image_token_id,
        pad_id, config_path=None, total_tokens=30, depth=3, top_k=8, threshold=1.0,
    ):
        self.method = "eagle3"
        self.depth = depth
        self.image_token_id = image_token_id
        # Pinned initialize_tree uses tokenizer.pad_token_id or zero.
        self.pad_id = pad_id or 0
        if top_k < 1 or depth < 0 or not 2 <= total_tokens <= 1 + top_k + depth * top_k**2:
            raise ValueError("Invalid EAGLE-3 draft tree budget/depth/top_k")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        Model, Config = _eagle3_classes(upstream_root)
        checkpoint_path = Path(checkpoint_path).resolve(strict=True)
        directory = checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent
        config_path = Path(config_path) if config_path is not None else directory / "config.json"
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
        required = {
            "hidden_size", "vocab_size", "draft_vocab_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "intermediate_size",
        }
        if not required <= raw_config.keys():
            raise ValueError(f"EAGLE-3 config missing architecture fields: {sorted(required - raw_config.keys())}")
        config = Config.from_dict(raw_config)
        self.target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        self.head = target_model.get_output_embeddings() if hasattr(target_model, "get_output_embeddings") else target_model.lm_head
        if self.head is None or tuple(self.head.weight.shape) != (config.vocab_size, self.target_hidden_size):
            raise ValueError("EAGLE-3 vocabulary/target feature width does not match the supplied target")
        if not 1 <= top_k <= config.draft_vocab_size <= config.vocab_size:
            raise ValueError("Invalid EAGLE-3 draft vocabulary or top_k")
        if not 0 <= self.pad_id < config.vocab_size:
            raise ValueError("EAGLE-3 pad token is outside the target vocabulary")
        state, weight_path = _checkpoint_state(checkpoint_path)
        state, renamed = _normalize_keys(state)
        self.spec_layer = Model(
            config, load_emb=False, bias=raw_config.get("bias", True),
            total_tokens=total_tokens, depth=depth, top_k=top_k, threshold=threshold,
        )
        embedding_source = "checkpoint"
        if "embed_tokens.weight" not in state:
            if hasattr(config, "target_hidden_size"):
                raise ValueError("Missing EAGLE-3 draft embedding with target_hidden_size is unsupported by pinned loading")
            embedding = target_model.get_input_embeddings()
            if tuple(embedding.weight.shape) != (config.vocab_size, config.hidden_size):
                raise ValueError("Target embedding does not fit the EAGLE-3 missing-embedding exception")
            if embedding.weight.device != self.head.weight.device or embedding.weight.dtype != self.head.weight.dtype:
                raise ValueError("EAGLE-3 requires target embeddings and output head on one device/dtype")
            self.spec_layer.embed_tokens.weight = embedding.weight
            state["embed_tokens.weight"] = embedding.weight.detach()
            embedding_source = "shared_target_input_embeddings"
        _strict_load(self.spec_layer, state, "eagle3")
        if state["d2t"].dtype != torch.long or state["t2d"].dtype != torch.bool:
            raise ValueError("EAGLE-3 vocabulary maps must retain their long/bool dtypes")
        mapped = torch.arange(config.draft_vocab_size) + state["d2t"].cpu()
        if bool((mapped < 0).any()) or bool((mapped >= config.vocab_size).any()):
            raise ValueError("EAGLE-3 d2t offsets map outside the target vocabulary")
        del state
        self.spec_layer.to(device=self.head.weight.device, dtype=self.head.weight.dtype).eval()
        self.spec_layer.init_tree()
        self._rotary = [module for module in self.spec_layer.modules()
                        if all(hasattr(module, field) for field in ROTARY_FIELDS)]
        self._initial_rotary = self._capture_rotary()
        self._states = {}
        self._lock = threading.Lock()
        self.metadata = {
            "upstream_commit": UPSTREAM_COMMIT, "method": self.method,
            "checkpoint_path": str(weight_path), "config_path": str(config_path.resolve()),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "checkpoint_model_type": raw_config.get("model_type"),
            "config_parser_model_type": Config.model_type,
            "total_tokens": total_tokens, "depth": depth, "top_k": top_k, "threshold": threshold,
            "drafting_policy": "sequential_per_request_shared_weights",
            "checkpoint_loading": "strict_with_target_embedding_exception",
            "embedding_source": embedding_source, "normalized_checkpoint_keys": renamed,
            "target_feature_indices": [0, 1, 2], "zero_image_features": True,
            "prefill_image_ids": "replace_with_tokenizer_pad",
            "draft_vocab_size": config.draft_vocab_size,
            "historical_caveat": "Preserves MMSpec EAGLE-3 path with historically low acceptance",
        }
        self.reset()

    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        if hidden.ndim != 3 or hidden.shape[-1] != 3 * self.target_hidden_size:
            raise ValueError("EAGLE-3 requires concatenated hs[0], hs[1], hs[2] target features")
        if inputs_embeds is not None and tuple(inputs_embeds.shape) != (*hidden.shape[:2], self.target_hidden_size):
            raise ValueError("EAGLE-3 prefill embeddings do not align with target feature queries")
        # topK_genrate ignores inputs_embeds and image_mask in pinned EAGLE-3.
        # Only initialize_tree replaces image IDs; update_inference_inputs does not.
        if request_id not in self._states:
            full_ids = full_ids.clone()
            if self.image_token_id is not None:
                full_ids[full_ids == self.image_token_id] = self.pad_id
        return super().propose(request_id, hidden, full_ids, image_mask=image_mask)
