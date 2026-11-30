"""Scoped output-head projection policy for the fixed HF target engine."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F


@contextmanager
def last_token_logits(model, enabled=True, check=None):
    """Project only the final prefill query while preserving full hidden/KV state.

    Transformers 4.51.3 Qwen2.5-VL does not expose logits_to_keep. Its output head
    is separate from the decoder, so slicing the head's input avoids allocating
    [B, prompt_length, vocabulary] logits without changing decoder computation.
    Use only for prefills whose consumer needs the final prediction. Recycling
    needs every prompt logit row and must pass enabled=False. Verification also
    needs every query prediction and must execute outside this context.

    Models without an output head (e.g. scripted target test doubles) are left
    unchanged. This scopes a module hook to synchronous execution on one target;
    it is not intended for overlapping forwards on that same model instance.
    ``check`` optionally receives a full-versus-reduced projection audit. This
    requires nn.Linear and batch <= 2, and computes the full head only when the
    dictionary is supplied. Every call records row-wise final argmax agreement,
    maximum absolute logit deltas, and tensor shapes. Diagnostic work belongs in
    smoke validation, never in measured performance runs.
    """
    if check is not None:
        check.update(enabled=bool(enabled), checked=False, passed=False, calls=[])
    if not enabled:
        if check is not None:
            check["reason"] = "projection_disabled"
        yield
        return
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if getter is not None else getattr(model, "lm_head", None)
    if head is None:
        if check is not None:
            check["reason"] = "output_head_unavailable"
        yield
        return
    if check is not None and not isinstance(head, torch.nn.Linear):
        raise ValueError("Full-head projection diagnostics require an nn.Linear output head")
    captured = {}

    def select_last(module, args):
        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
            raise ValueError("Last-token projection requires output-head input [batch, query, hidden]")
        if args[0].shape[1] < 1:
            raise ValueError("Last-token projection cannot process an empty query")
        if check is not None:
            if args[0].shape[0] > 2:
                raise ValueError("Full-head projection diagnostics are restricted to batch <= 2")
            captured["input"] = args[0]
        return (args[0][:, -1:, :], *args[1:])

    def audit(module, args, reduced):
        hidden = captured.pop("input")
        with torch.no_grad():
            # Calling module(hidden) would recurse through this hook and the
            # slicing pre-hook. nn.Linear.forward is exactly this F.linear call.
            full = F.linear(hidden, module.weight, module.bias)
            expected = full[:, -1:, :]
            if reduced.shape != expected.shape:
                raise ValueError("Reduced output head did not produce exactly one query logit row")
            delta = (reduced.detach().float() - expected.float()).abs().flatten(1).amax(1)
            actual_ids = reduced[:, -1].argmax(-1)
            expected_ids = expected[:, -1].argmax(-1)
            equal = (actual_ids == expected_ids).tolist()
            record = {
                "input_shape": list(hidden.shape), "full_logits_shape": list(full.shape),
                "reduced_logits_shape": list(reduced.shape), "last_argmax_equal": equal,
                "full_last_argmax": expected_ids.tolist(), "reduced_last_argmax": actual_ids.tolist(),
                "max_abs_delta": float(delta.max()), "max_abs_delta_per_row": delta.tolist(),
            }
        check["calls"].append(record)
        check["checked"] = True
        check["passed"] = all(all(call["last_argmax_equal"]) for call in check["calls"])

    handle = head.register_forward_pre_hook(select_last)
    audit_handle = None
    try:
        if check is not None:
            audit_handle = head.register_forward_hook(audit)
        yield
    except BaseException as error:
        if check is not None:
            check["passed"] = False
            check["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        handle.remove()
        if audit_handle is not None:
            audit_handle.remove()
        captured.clear()
