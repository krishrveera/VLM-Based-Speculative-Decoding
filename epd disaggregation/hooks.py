"""Launch stock SGLang 1.0.0 with process-local timing wrappers, including spawn children."""
from collections import deque
from functools import wraps
from importlib.machinery import PathFinder
import json
import os
import runpy
import sys
import threading
import time


_pending = deque()
_started = False


def _writer():
    # Only query completed event pairs here. The scheduler never waits for the profiler.
    import torch

    origin = None
    with open(os.environ["SPECEPD_EVENTS"], "a", buffering=1) as output:
        while True:
            time.sleep(0.02)
            while _pending:
                row, begin, end = _pending[0]
                if end is not None:
                    if not end.query():
                        break
                    if origin is None:
                        origin = begin
                        try:
                            device_uuid = str(torch.cuda.get_device_properties(row["device"]).uuid)
                        except Exception:
                            device_uuid = None
                    row.update(gpu_ms=origin.elapsed_time(begin),
                               uuid=device_uuid,
                               ms=begin.elapsed_time(end),
                               peak_mib=torch.cuda.max_memory_allocated() / 2**20)
                output.write(json.dumps(row) + "\n")
                _pending.popleft()


def _record(row, begin=None, end=None):
    global _started
    _pending.append((row, begin, end))
    if not _started:
        _started = True
        threading.Thread(target=_writer, daemon=True).start()


def _time_call(method, phase):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        import torch

        batch = args[0] if args else kwargs.get("batch")
        label = phase
        if phase == "encode":
            items = args[0] if args else kwargs["items"]
            size = sum(len(item.image_grid_thw) for item in items)
        else:
            if batch is None:
                return method(self, *args, **kwargs)
            if phase == "ar" and batch.forward_mode.is_extend():
                label = "prefill"
            elif phase in ("ar", "round") and not batch.forward_mode.is_decode():
                return method(self, *args, **kwargs)
            size = len(batch.seq_lens)
        row = dict(t=time.monotonic(), phase=label, n=size, device=torch.cuda.current_device())
        if phase in ("draft_prefill", "draft_extend"):
            if phase == "draft_prefill":
                states = args[1] if len(args) > 1 else kwargs["target_hidden_states"]
            else:
                result = args[1] if len(args) > 1 else kwargs["batch_result"]
                states = result.logits_output.hidden_states
            if states is not None:
                row["features"] = dict(phase=phase, shape=list(states.shape),
                                       dtype=str(states.dtype).removeprefix("torch."),
                                       bytes=states.numel() * states.element_size())
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        result = method(self, *args, **kwargs)
        end.record()
        _record(row, begin, end)
        return result
    return wrapped


def _queue_wait(method):
    @wraps(method)
    async def wrapped(self, group, *args, **kwargs):
        if kwargs.get("observe_queue_wait", True):
            now = time.time()
            for pending in group:
                _record(dict(t=time.monotonic(), phase="queue", n=1,
                             ms=max(0, (now - pending.submit_time) * 1000)))
        return await method(self, group, *args, **kwargs)
    return wrapped


_HOOKS = {
    "sglang.srt.models.qwen2_5_vl": [
        ("Qwen2_5_VLForConditionalGeneration", "get_image_feature", "encode"),
    ],
    "sglang.srt.disaggregation.encoder.runtime": [
        ("EncoderScheduler", "_dispatch_group", "queue"),
    ],
    "sglang.srt.managers.tp_worker": [
        ("TpModelWorker", "forward_batch_generation", "ar"),
    ],
    "sglang.srt.speculative.eagle_worker_v2": [
        ("EagleDraftWorker", "draft", "draft"),
        ("EagleDraftWorker", "_draft_extend_for_prefill", "draft_prefill"),
        ("EagleDraftWorker", "_draft_extend_for_decode", "draft_extend"),
        ("EAGLEWorkerV2", "verify", "verify"),
        ("EAGLEWorkerV2", "forward_batch_generation", "round"),
    ],
}


class _Observe:
    """Install after each original module loads, without forcing early CUDA imports."""

    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname not in _HOOKS:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        execute = spec.loader.exec_module

        def instrument(module):
            execute(module)
            for name, attr, phase in _HOOKS[fullname]:
                cls = getattr(module, name)
                method = getattr(cls, attr)
                wrapped = _queue_wait(method) if phase == "queue" else _time_call(method, phase)
                setattr(cls, attr, wrapped)

        spec.loader.exec_module = instrument
        return spec


if __name__ in ("__main__", "__mp_main__"):
    sys.meta_path.insert(0, _Observe)
if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
