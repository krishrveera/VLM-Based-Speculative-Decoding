"""Independent pinned Lookahead caches and its released storage-order verifier.

The upstream verifier walks storage order even when the retrieved mask branches.
Preserving that behavior can disagree with greedy; the runner must keep such
paths diagnostic until correctness validation passes. Never replace this with
longest-path verification and still label it the released algorithm.
"""
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import torch

from core import verify_greedy


UPSTREAM_COMMIT = "290486861eabd746075ca776adb66175636c1fc0"


def upstream_cache(root):
    root = Path(root).resolve(strict=True)
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != UPSTREAM_COMMIT:
        raise ValueError("Lookahead requires the pinned MMSpec revision")
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "method/lookahead"], check=True)
    package = "_specvlm_lookahead_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(root / "method" / "lookahead")]
        sys.modules[package] = module
    return importlib.import_module(f"{package}.common.lookahead_cache").LookaheadCache


class LookaheadAdapter:
    method = "lookahead"

    def __init__(self, upstream_root, decoding_length=64, branch_length=12):
        self.cache_class = upstream_cache(upstream_root)
        self.decoding_length = decoding_length
        self.branch_length = branch_length
        self.requests = {}
        self.metadata = {
            "method": self.method, "upstream_commit": UPSTREAM_COMMIT,
            "decoding_length": decoding_length, "branch_length": branch_length,
            "proposal": "unchanged upstream LookaheadCache.hier_get",
            "verification": "released storage-order greedy prefix under hierarchical masks",
            "cache_lifetime": "fresh per request per conversation turn; complete history is reseeded",
            "historical_difference": "upstream model-global cross-question cache sharing is removed",
            "correctness_caveat": "storage order need not follow tree ancestry; compare to greedy before promotion",
        }

    def reset(self):
        self.requests.clear()

    def release(self, request_id):
        self.requests.pop(request_id, None)

    def propose(self, request_id, hidden, full_ids, inputs_embeds=None, image_mask=None):
        if full_ids.ndim != 2 or full_ids.shape[0] != 1:
            raise ValueError("Lookahead proposal requires one request")
        ids = full_ids[0].tolist()
        if request_id not in self.requests:
            cache = self.cache_class()
            cache.put(ids[:-1], branch_length=self.branch_length, mode="input", idx=0)
            cache.stream_put(ids[-1:], branch_length=self.branch_length, mode="output", idx=0)
            self.requests[request_id] = {"cache": cache, "ids": ids}
        state = self.requests[request_id]
        if state["ids"] != ids:
            raise ValueError("Lookahead committed history differs from target request")
        candidate, masks, _ = state["cache"].hier_get(
            ids, decoding_length=self.decoding_length, branch_length=self.branch_length)
        # Reproduce spec_model_lookahead.py's explicit root replacement and mask.
        draft = list(candidate[1:])
        count = len(draft) + 1
        mask = np.zeros((count, count), dtype=np.int64)
        mask[:, 0] = 1
        if draft:
            mask[1:, 1:] = masks[1:, 1:]
        paths = [np.flatnonzero(row).tolist() for row in mask]
        width = max(map(len, paths))
        retrieve = [path + [-1] * (width - len(path)) for path in paths]
        device = full_ids.device
        return (torch.tensor([[ids[-1]] + draft], device=device),
                torch.tensor(retrieve, device=device),
                torch.as_tensor(mask, device=device)[None, None],
                torch.as_tensor(mask.sum(-1) - 1, device=device))

    def verify(self, tree, predictions):
        tokens, accepted = verify_greedy(tree.tokens.tolist()[1:], predictions[:tree.tokens.numel()])
        return tokens, accepted, list(range(len(tokens)))

    def commit(self, request_id, tokens, finished):
        state = self.requests[request_id]
        state["ids"].extend(tokens)
        state["cache"].stream_put(tokens, branch_length=self.branch_length,
                                   final=finished, mode="output", idx=0)
