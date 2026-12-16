"""Single-image Qwen2.5-VL target and one-proposal Rayzl EAGLE-3 in eager PyTorch."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import traces


def prepare(params, folder):
    from transformers import AutoProcessor
    from PIL import Image

    processor = AutoProcessor.from_pretrained(params["target"], local_files_only=True)
    prepared = []
    for (qid, payload), row in zip(traces.preload(folder, params["target"]),
                                   json.loads((folder / "requests.json").read_bytes()), strict=True):
        with Image.open(folder / row["image"]) as image:
            x = processor(text=[json.loads(payload)["text"]], images=[image.convert("RGB")],
                          return_tensors="pt")
        prepared.append((qid, x))
    return prepared


def eagle(weights, state):
    """Consume all newly committed features, including those from skipped rounds."""
    def linear(x, name):
        return F.linear(x, weights[name + ".weight"])

    def norm(x, name):
        return F.rms_norm(x, (3584,), weights[name + ".weight"], eps=1e-6)

    base = state.draft_length
    features, embeddings, positions = [
        torch.cat([piece[i].to("cuda:0") for piece in state.pending], dim=0)
        for i in range(3)]
    n = features.size(0)
    if base + n != state.prompt + len(state.tokens) - 1:
        raise RuntimeError("stale draft prefix")
    h = linear(features, "fc")
    z = torch.cat((norm(embeddings, "midlayer.input_layernorm"),
                   norm(h, "midlayer.hidden_norm")), dim=-1)

    def project(name):
        return linear(z, "midlayer.self_attn." + name + "_proj").view(n, -1, 128).transpose(0, 1)

    # Qwen multimodal rotary sections, with temporal/height/width coordinates.
    angle = (positions.float()[:, :, None] * state.inv_freq).split((16, 24, 24), -1)
    angle = torch.cat([piece[:, i] for i, piece in enumerate(angle)], -1).repeat(1, 2)
    cos, sin = angle.cos().to(h.dtype), angle.sin().to(h.dtype)

    def rotate(x):
        return x * cos + torch.cat((-x[..., 64:], x[..., :64]), dim=-1) * sin

    q, k, v = rotate(project("q")), rotate(project("k")), project("v")
    if base:
        k, v = torch.cat((state.k, k), 1), torch.cat((state.v, v), 1)
    # No extra hidden states needed for a one-position proposal. All prior K/V are valid.
    y = F.scaled_dot_product_attention(q[:, -1:], k.repeat_interleave(7, 0),
                                        v.repeat_interleave(7, 0))
    y = linear(y.reshape(1, 3584), "midlayer.self_attn.o_proj") + h[-1:]
    x = norm(y, "midlayer.post_attention_layernorm")
    mlp = F.silu(linear(x, "midlayer.mlp.gate_proj")) * linear(x, "midlayer.mlp.up_proj")
    y = norm(y + linear(mlp, "midlayer.mlp.down_proj"), "norm")
    hot = linear(y, "lm_head").argmax()
    proposal = hot + weights["d2t"][hot]
    state.k, state.v, state.draft_length = k, v, base + n
    state.pending.clear()
    return (state.qid, len(state.tokens), int(proposal.item()), n)


class Model:
    def __init__(self, params):
        from transformers import Qwen2_5_VLForConditionalGeneration
        torch.manual_seed(42)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            params["target"], local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval()
        self.visual = model.model.visual.to("cuda:0")
        self.positions = model.model.get_rope_index
        self.prefill_model = model.model.language_model.to("cuda:1")
        self.head1 = model.lm_head.to("cuda:1")
        self.decoder = copy.deepcopy(self.prefill_model).to("cuda:2")
        self.head2 = copy.deepcopy(self.head1).to("cuda:2")
        self.image_token = model.config.image_token_id
        eos = model.generation_config.eos_token_id or model.config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.weights = load_file(str(Path(params["draft"]) / "model.safetensors"), device="cuda:0")
        self.inv_freq = 1000000.0 ** (-torch.arange(0, 128, 2, device="cuda:0").float() / 128)
        for worker in (self.decoder, self.prefill_model):
            worker.features = []
            for i in (2, 14, 25):
                worker.layers[i].register_forward_pre_hook(
                    lambda layer, args, w=worker: w.features.append(args[0]))
        print("E / draft / P / D", next(self.visual.parameters()).device,
              self.weights["fc.weight"].device, self.head1.weight.device,
              self.head2.weight.device, "EOS", sorted(self.eos), flush=True)

    @torch.inference_mode()
    def encode(self, item):
        start = time.perf_counter()
        _, x = item
        features = self.visual(x.pixel_values.to("cuda:0", torch.bfloat16),
                               grid_thw=x.image_grid_thw.to("cuda:0")).pooler_output
        torch.cuda.current_stream(0).synchronize()
        return features, start, time.perf_counter()

    @torch.inference_mode()
    def prefill(self, item, vision):
        qid, x = item
        features, begin, end = vision
        ids = x.input_ids.to("cuda:1")
        token_types = x.get("mm_token_type_ids", (x.input_ids == self.image_token).int())
        pos, _ = self.positions(x.input_ids, token_types, image_grid_thw=x.image_grid_thw)
        pos = pos[-3:]
        embeds = self.prefill_model.embed_tokens(ids)
        embeds[ids == self.image_token] = features.to("cuda:1").reshape(-1, 3584)
        self.prefill_model.features.clear()
        out = self.prefill_model(inputs_embeds=embeds, position_ids=pos.to("cuda:1"), use_cache=True)
        first = self.head1(out.last_hidden_state[:, -1]).argmax(-1)
        token = first.item()
        first_time = time.perf_counter()
        cache = out.past_key_values
        for layer in cache.layers:
            layer.keys = layer.keys.to("cuda:2")
            layer.values = layer.values.to("cuda:2")
            layer.device = torch.device("cuda:2")
        h = torch.cat(self.prefill_model.features, dim=-1)[0]
        shifted = torch.cat((embeds[0, 1:], self.prefill_model.embed_tokens(first)), dim=0)
        return SimpleNamespace(qid=qid, cache=cache, tokens=[token], draft_length=0,
                               inv_freq=self.inv_freq, prompt=ids.size(1),
                               pending=[(h, shifted, pos[:, 0].T.to("cuda:1"))],
                               next_pos=int(pos.max()) + 1, first=first_time, last=first_time,
                               enc_begin=begin, enc_end=end)

    @torch.inference_mode()
    def draft(self, state):
        start = time.perf_counter()
        proposal = eagle(self.weights, state)
        return proposal, start, time.perf_counter()

    @torch.inference_mode()
    def step(self, state, proposal):
        from custom_schedule import commit_tokens
        tokens = state.tokens
        width = len(tokens)
        inputs = [tokens[-1]]
        if proposal is not None:
            if proposal[:2] != (state.qid, width):
                raise RuntimeError("wrong proposal owner")
            inputs.append(proposal[2])
        pos = torch.arange(state.next_pos, state.next_pos + len(inputs),
                           device="cuda:2").view(1, 1, -1).expand(3, 1, -1)
        self.decoder.features.clear()
        out = self.decoder(input_ids=torch.tensor([inputs], device="cuda:2"),
                           position_ids=pos, past_key_values=state.cache, use_cache=True)
        choices = self.head2(out.last_hidden_state[0]).argmax(-1).tolist()
        emitted, accepted = commit_tokens(choices, proposal, self.eos, traces.CAP - width)
        tokens.extend(emitted)
        state.last = time.perf_counter()
        n = len(emitted)
        state.cache.crop(state.prompt + len(tokens) - 1)
        state.next_pos += n
        hidden = torch.cat(self.decoder.features, dim=-1)[0, :n]
        embed = self.decoder.embed_tokens(torch.tensor(emitted, device="cuda:2"))
        state.pending.append((hidden, embed, pos[:, 0, :n].T))
        return accepted
