"""Let SGLang's EAGLE-1 draft (llama_eagle.py) accept image inputs.

SGLang replaces image placeholder tokens with hashed pad ids outside the
vocabulary. Its EAGLE-3 draft reads the target's image-aware input embeddings
(forward_batch.mm_input_embeds) instead of looking those ids up; the EAGLE-1
draft does not, and crashes with an out-of-bounds embedding gather. This copies
the EAGLE-3 logic into the EAGLE-1 forward. A backup is kept as llama_eagle.py.orig.

usage: python patch_sglang_eagle1.py <path to sglang/srt/models/llama_eagle.py>
"""
import os
import shutil
import sys

OLD = """        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds
"""
NEW = """        if input_embeds is None:
            # Multimodal targets: use the target model's image-aware input
            # embeddings, as llama_eagle3.py does. Image placeholder ids are
            # hashed pad values outside the vocabulary.
            hidden_states = forward_batch.mm_input_embeds
            if (
                forward_batch.forward_mode.is_extend()
                and forward_batch.contains_mm_inputs()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                assert hidden_states is not None
                last_indices = (
                    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
                ).long()
                hidden_states[last_indices] = self.embed_tokens(input_ids[last_indices])
            if hidden_states is None:
                hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds
"""

if __name__ == "__main__":
    path = sys.argv[1]
    src = open(path).read()
    if NEW in src:
        print("already patched")
        sys.exit(0)
    if src.count(OLD) != 1:
        sys.exit("anchor not found exactly once; SGLang version differs")
    if not os.path.exists(path + ".orig"):
        shutil.copy(path, path + ".orig")
    open(path, "w").write(src.replace(OLD, NEW))
    print("patched", path)
