"""Per-request MMSpec token-recycling state for shared target verification.

This ports the released adjacency-chain algorithm, including its non-greedy
cycle escapes. It does not replace Recycling with prompt lookup or discard
logits from rejected drafts. Target execution and EOS/length limits are owned
by the batch engine; no checkpoint or target model is loaded here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import torch

from core import verify_greedy


UPSTREAM_COMMIT = "290486861eabd746075ca776adb66175636c1fc0"


def _cycle(tokens, minimum, maximum):
    return any(len(tokens) >= 2 * n and tokens[-n:] == tokens[-2 * n:-n]
               for n in range(minimum, maximum + 1))


@dataclass(frozen=True)
class RecyclingVerification:
    tokens: list[int]
    accepted_draft_tokens: int
    raw_accepted_draft_tokens: int
    cycle_escape: dict | None = None


@dataclass
class _Request:
    adjacency: torch.Tensor
    generated: list[int]


class UpstreamRecyclingAdapter:
    """Pinned chain proposal, all-position adjacency update, and escape policy.

    ``seed`` needs unpadded prompt logits, one row per prompt token. ``verify``
    needs raw logits for [pending token] + the exact proposed chain, so both
    adjacency updates and non-greedy escape tokens use the original scores.
    ``commit`` receives only the tokens emitted by the engine after EOS/length
    truncation. Requests must not share their adjacency matrix or history.
    """

    method = "recycling"

    def __init__(self, upstream_root, vocab_size, image_token_id=None, *,
                 matrix_top_k=8, draft_len=10):
        root = Path(upstream_root).resolve(strict=True)
        actual = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
        ).strip()
        if actual != UPSTREAM_COMMIT:
            raise ValueError(f"MMSpec revision {actual} != required {UPSTREAM_COMMIT}")
        subprocess.run(
            ["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "method/recycling"],
            check=True,
        )
        if not 1 <= matrix_top_k <= vocab_size or draft_len < 1:
            raise ValueError("Invalid Recycling vocabulary/top-k/draft-length configuration")
        self.vocab_size = vocab_size
        self.image_token_id = image_token_id
        self.matrix_top_k = matrix_top_k
        self.draft_len = draft_len
        self._requests = {}
        self.metadata = {
            "method": self.method, "upstream_commit": UPSTREAM_COMMIT,
            "upstream_root": str(root), "matrix_top_k": matrix_top_k, "draft_len": draft_len,
            "algorithm": "pinned adjacency top-1 chain with all-position top-k refresh",
            "proposal_cycle_guard": {"ngram_min": 1, "ngram_max": 10,
                                     "context_tokens": draft_len * 5},
            "escape_policy": {"ngram_min": 2, "ngram_max": 20,
                              "context_tokens": 50, "max_attempts": 20},
            "tail_guard": {"ngram_min": 1, "ngram_max": 64,
                           "min_repeats": 5, "min_generated_tokens": 50},
            "duplicate_adjacency_updates": "deterministic last occurrence wins",
            "stop_policy": "common first-EOS and output-limit truncation",
        }

    def reset(self):
        self._requests.clear()

    def release(self, request_id):
        self._requests.pop(request_id, None)

    def _update(self, state, token_ids, logits):
        if logits.ndim != 2 or logits.shape != (len(token_ids), self.vocab_size):
            raise ValueError("Recycling needs one raw vocabulary-logit row per forwarded token")
        if not token_ids:
            raise ValueError("Recycling cannot update an empty forwarded sequence")
        topk = logits.topk(self.matrix_top_k, dim=-1).indices
        # The upstream comment specifies last occurrence wins. Explicit unique
        # indices avoid CUDA duplicate-index assignment races while preserving
        # that exact rule and including rejected draft positions.
        last = {int(token): index for index, token in enumerate(token_ids)}
        ids = torch.tensor(list(last), dtype=torch.long, device=logits.device)
        rows = torch.tensor(list(last.values()), dtype=torch.long, device=logits.device)
        state.adjacency[ids] = topk.index_select(0, rows)

    def seed(self, request_id, prompt_ids, prefill_logits, first_token):
        if request_id in self._requests:
            raise ValueError("Recycling request already seeded")
        state = _Request(torch.zeros(self.vocab_size, self.matrix_top_k, dtype=torch.long,
                                     device=prefill_logits.device), [int(first_token)])
        self._update(state, list(prompt_ids), prefill_logits)
        self._requests[request_id] = state

    def should_stop(self, request_id):
        tokens = self._requests[request_id].generated
        if len(tokens) < 50:
            return False
        return any(tokens[-5 * n:] == tokens[-n:] * 5
                   for n in range(1, min(64, len(tokens) // 5) + 1))

    def propose(self, request_id):
        state = self._requests[request_id]
        current = state.generated[-1]
        recent = state.generated[-self.draft_len * 5:]
        draft = []
        for _ in range(self.draft_len):
            token = int(state.adjacency[current, 0])
            if token == 0 or token == self.image_token_id or _cycle(recent + draft + [token], 1, 10):
                break
            draft.append(token)
            current = token
        return draft

    def verify(self, request_id, draft_tokens, logits):
        state = self._requests[request_id]
        draft_tokens = [int(token) for token in draft_tokens]
        self._update(state, [state.generated[-1]] + draft_tokens, logits)
        predictions = logits.argmax(-1).tolist()
        context = state.generated[-50:]
        if not draft_tokens:
            token = predictions[0]
            scores = logits[0].clone()
            suppressed = []
            for _ in range(20):
                if not _cycle(context + [token], 2, 20):
                    break
                suppressed.append(token)
                scores[token] = float("-inf")
                token = int(scores.argmax())
            escape = ({"phase": "fallback", "output_offset": 0,
                       "original_token": predictions[0], "replacement_token": token,
                       "suppressed_token_ids": suppressed} if suppressed else None)
            return RecyclingVerification([token], 0, 0, escape)

        tokens, raw_accepted = verify_greedy(draft_tokens, predictions)
        safe = []
        for position, token in enumerate(tokens):
            if not _cycle(context + safe + [token], 2, 20):
                safe.append(token)
                continue
            scores = logits[position].clone()
            suppressed = []
            for _ in range(20):
                rescue = int(scores.argmax())
                if not _cycle(context + safe + [rescue], 2, 20):
                    break
                suppressed.append(rescue)
                scores[rescue] = float("-inf")
            # Upstream uses the twentieth candidate if all attempts fail; it
            # does not recompute a twenty-first candidate in this branch.
            escape = {"phase": "post_acceptance", "output_offset": position,
                      "original_token": token, "replacement_token": rescue,
                      "suppressed_token_ids": suppressed}
            return RecyclingVerification(safe + [rescue], min(raw_accepted, len(safe)),
                                         raw_accepted, escape)
        return RecyclingVerification(tokens, raw_accepted, raw_accepted)

    def commit(self, request_id, emitted_tokens):
        tokens = [int(token) for token in emitted_tokens]
        if not tokens:
            raise ValueError("Recycling commit needs an emitted prefix")
        self._requests[request_id].generated.extend(tokens)
