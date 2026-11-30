"""Pure request state and prompt-lookup logic; no GPU or model imports."""
from dataclasses import dataclass, field


@dataclass
class RequestState:
    request_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    stop_ids: set[int]
    generated: list[int] = field(default_factory=list)
    accepted: list[int] = field(default_factory=list)
    proposed: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    first_token_s: float | None = None
    finished_s: float | None = None

    def commit(self, tokens, timestamp):
        """Commit only through the first EOS or length limit, independently per row."""
        count = 0
        for token in tokens:
            if self.finish_reason is not None:
                break
            self.generated.append(int(token))
            count += 1
            if self.first_token_s is None:
                self.first_token_s = timestamp
            if token in self.stop_ids:
                self.finish_reason = "eos"
            elif len(self.generated) >= self.max_new_tokens:
                self.finish_reason = "length"
            if self.finish_reason:
                self.finished_s = timestamp
        return count


def verify_greedy(draft, predictions):
    """Predictions[j] follows pending_token + draft[:j]; return accepted + correction."""
    if len(predictions) != len(draft) + 1:
        raise ValueError("Verification needs one prediction beyond the draft")
    accepted = 0
    while accepted < len(draft) and draft[accepted] == predictions[accepted]:
        accepted += 1
    return list(draft[:accepted]) + [predictions[accepted]], accepted


def prompt_lookup(ids, image_token_id, ngram=4, n_pred=10):
    """Pinned MMSpec PLD proposal: latest non-overlapping 4-gram, up to 10 tokens.

    Search excludes the final query window; reject candidates containing image tokens.
    This is a CPU list implementation of method/pld/spec_model_pld.py:370-418.
    """
    if len(ids) < 2 * ngram:
        return []
    query = ids[-ngram:]
    if image_token_id in query:
        return []
    for index in range(len(ids) - 2 * ngram, -1, -1):
        if ids[index:index + ngram] == query:
            candidate = ids[index + ngram:index + ngram + n_pred]
            if image_token_id not in candidate:
                return candidate
    return []


def repetitive_tail(ids):
    """Preserve upstream PLD's explicit anti-loop stop, separately labeled in output."""
    if len(ids) < 64:
        return False
    for width in range(1, min(32, len(ids) // 12) + 1):
        if ids[-width * 12:] == ids[-width:] * 12:
            return True
    return False
