"""Request-local wrappers for the pinned MMSpec dynamic suffix automaton.

SAM proposals and automaton updates call the upstream implementation unchanged.
Target verification belongs to the shared linear engine. The released SAM also
removes one repeated phrase after three consecutive copies and stops; this
behavior is deliberately retained and reported instead of called lossless.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import torch

from core import verify_greedy


UPSTREAM_COMMIT = "290486861eabd746075ca776adb66175636c1fc0"


def _upstream_draft_class(upstream_root):
    root = Path(upstream_root).resolve(strict=True)
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"MMSpec revision {commit} != required {UPSTREAM_COMMIT}")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "method/sam"],
        check=True,
    )
    package = "_specvlm_sam_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if package not in sys.modules:
        module = ModuleType(package)
        module.__path__ = [str(root / "method" / "sam")]
        sys.modules[package] = module
    return importlib.import_module(f"{package}.samd.sam_draft").DraftModel


def repeated_phrase_length(token_ids):
    """Match spec_model_sam.py's fixed 3-copy, shortest 2..32-gram guard."""
    for width in range(2, min(32, len(token_ids) // 3) + 1):
        if token_ids[-3 * width:] == token_ids[-width:] * 3:
            return width
    return 0


@dataclass(frozen=True)
class SamCommitResult:
    round_index: int
    generated_token_ids: tuple[int, ...]
    trim_tail_tokens: int = 0
    trimmed_token_ids: tuple[int, ...] = ()
    trimmed_accepted_by_round: dict[int, int] = field(default_factory=dict)
    finish_reason: str | None = None


@dataclass
class _Request:
    draft: object
    generated: list[int]
    # None denotes the initial token or a target correction/bonus token.
    accepted_origins: list[int | None]
    rounds: int = 0
    stopped: bool = False


class UpstreamSamAdapter:
    """Independent automata with the same prompt+first-token seeding as MMSpec.

    Engine contract: seed once after prefill, propose before each shared target
    call, verify its request-local prediction slice, then commit only tokens
    actually emitted through EOS/length. Pass the count of accepted draft tokens
    in that emitted prefix. If commit returns a trim, replace the request's
    generated IDs with ``generated_token_ids``, subtract the supplied accepted
    counts from their original rounds, and retire the row. The automaton is not
    rolled back after a trim because upstream stops immediately at this point.
    """

    method = "sam"

    def __init__(self, upstream_root, device="cpu"):
        self._draft_class = _upstream_draft_class(upstream_root)
        self.device = torch.device(device)
        self._requests = {}
        self.metadata = {
            "method": "sam", "upstream_commit": UPSTREAM_COMMIT,
            "upstream_root": str(Path(upstream_root).resolve()),
            "algorithm": "unmodified MMSpec DraftModel/DynSAM lookup and update",
            "n_predicts": 40, "alpha": 4.0, "static_automaton": "NullStaticSAM",
            "seeding": "prompt tokens followed by first target token",
            "verification": "shared causal target forward; greedy accepted prefix plus correction",
            "repetition_guard": {"repeat_times": 3, "min_ngram": 2, "max_ngram": 32,
                                 "action": "remove one newest repeated phrase and stop"},
            "stop_policy": "common first-EOS and output-limit truncation before repeat guard",
        }

    def reset(self):
        self._requests.clear()

    def release(self, request_id):
        self._requests.pop(request_id, None)

    def seed(self, request_id, prompt_ids, first_token):
        if request_id in self._requests:
            raise ValueError("SAM request already seeded; release or reset it first")
        prompt_ids = [int(token) for token in prompt_ids]
        first_token = int(first_token)
        draft = self._draft_class(device=self.device)
        draft.reset()
        # Upstream seeds with a CPU tensor, then allocates proposal buffers on
        # the configured device. No model weights or image data are shared.
        draft.update(torch.tensor(prompt_ids + [first_token], dtype=torch.long))
        self._requests[request_id] = _Request(draft, [first_token], [None])

    def propose(self, request_id):
        state = self._requests[request_id]
        if state.stopped:
            raise ValueError("SAM request already stopped after repetitive-tail removal")
        _, tokens, _ = state.draft.lookup(state.generated[-1])
        return tokens.tolist()

    @staticmethod
    def verify(draft_tokens, predictions):
        """SAM's longest matching linear prefix followed by target correction."""
        return verify_greedy(draft_tokens, predictions)

    def commit(self, request_id, emitted_tokens, accepted_draft_tokens=0):
        state = self._requests[request_id]
        if state.stopped:
            raise ValueError("Cannot update a stopped SAM request")
        tokens = [int(token) for token in emitted_tokens]
        if not tokens or not 0 <= accepted_draft_tokens <= len(tokens):
            raise ValueError("Commit needs emitted tokens and a valid accepted-prefix count")
        index = state.rounds
        # The two updates mirror upstream's accepted-prefix then correction
        # sequence. A limit/EOS truncation may leave no correction to update.
        if accepted_draft_tokens:
            state.draft.update(torch.tensor(tokens[:accepted_draft_tokens], dtype=torch.long))
        if accepted_draft_tokens < len(tokens):
            state.draft.update(torch.tensor(tokens[accepted_draft_tokens:], dtype=torch.long))
        state.generated.extend(tokens)
        state.accepted_origins.extend(
            [index] * accepted_draft_tokens + [None] * (len(tokens) - accepted_draft_tokens)
        )
        state.rounds += 1
        trim = repeated_phrase_length(state.generated)
        removed, accepted_removed = (), {}
        if trim:
            removed = tuple(state.generated[-trim:])
            accepted_removed = dict(Counter(
                round_index for round_index in state.accepted_origins[-trim:]
                if round_index is not None
            ))
            del state.generated[-trim:]
            del state.accepted_origins[-trim:]
            state.stopped = True
        return SamCommitResult(
            round_index=index, generated_token_ids=tuple(state.generated),
            trim_tail_tokens=trim, trimmed_token_ids=removed,
            trimmed_accepted_by_round=accepted_removed,
            finish_reason="upstream_sam_repetition_guard" if trim else None,
        )
