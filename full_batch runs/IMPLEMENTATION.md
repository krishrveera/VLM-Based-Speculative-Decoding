# Implementation status and limits

## Implemented target path

`tools/engine.py` runs real batched Hugging Face Qwen2.5-VL target forwards for greedy and PLD. Each row owns its prompt, generated IDs, stop state, logical mRoPE positions, acceptance counts, and compact KV tensors. Prior caches are left-padded; variable verification queries are right-padded and masked. After verification only the committed prefix is retained, separately for each request. Finished requests leave the next forward.

This is a new correctness-first execution path. It packs and copies caches every round; those costs are measured and may materially reduce performance. It is not an optimized serving engine and results must not be presented as the best attainable batching performance of either algorithm. Fresh batch-1 runs are required.

PLD preserves the pinned implementation's latest matching 4-gram lookup, maximum 10-token proposal, image-token exclusion, greedy prefix verification, and explicit repetitive-tail guard. The guard remains labeled `upstream_pld_repetition_guard` and can make outputs differ from ordinary greedy. Verification combines the pending token and proposal into a single causal target forward, rather than upstream's two calls. EOS is truncated at the first stop token and acceptance counts only emitted draft tokens; corrections and bonus tokens are excluded. These are documented changes, not a claim of byte-identical upstream execution. Smoke validation blocks promotion if same-path greedy or serial output differs.

ViSpec and EAGLE-1 use `tools/tree_engine.py` with unchanged pinned upstream drafter proposals. The adapter isolates drafter KV, visual compression state, and rotary buffers per request while sharing model weights. Draft proposals execute sequentially; target tree verification executes once for all active requests with independent 4D ancestor masks and mRoPE positions. Accepted paths gather each request's KV and hidden features, excluding sibling branches. CPU tests compare tree-node logits and selected hidden states to independent serial prefixes, including unequal images, acceptance lengths, and EOS retirement. GPU validation is recorded per method, batch size, and configuration in the campaign evidence; an implemented path alone does not establish a validated cell.

Tree methods record draft and target-verification timings, with synchronization at each boundary; these costs are part of wall time. Greedy/PLD retain `null` phase timings. Total wall time includes all copying, packing, CPU proposal work, and GPU work. TPOT is elapsed time from first to last emitted token divided by subsequent token count; speculative tokens committed in a round share a timestamp. It is not a distribution of individual inter-token latencies.

## Method implementation and inherited behavior

All ten speculative methods and greedy have implementation paths and CPU tests; none is GPU-validated by that fact alone. Production checkpoint loading and batch-2 pilots are required per configuration; the active campaign records completed gates and full results separately. The audit is reproducible with `python tools/audit_upstream.py /path/to/MMSpec --out upstream_audit.json`, pinned to commit `2904868`.

- EAGLE-1 and ViSpec use their unchanged upstream proposal code with independent state. EAGLE's duplicate checkpoint embedding is accepted only after exact tensor equality; no arbitrary checkpoint mismatch is ignored.
- EAGLE-2 loads its own confidence-pruning proposal module and historical threshold 0.3, rather than substituting EAGLE-1's fixed tree.
- EAGLE-3 retains the released embedding/first-two-layer target feature convention, image-feature zeroing, draft head, and vocabulary mapping. Its checkpoint intentionally omits embeddings; the already-loaded target embeddings are reused. The historical configuration warning alone is not treated as proof of an architecture error.
- Medusa retains the released three residual heads and upstream beam/tree construction with its actual FSDP checkpoint format.
- MSD retains its Qwen2-VL draft decoder and visual feature replacement, isolates KV/rotary state, and scopes its module-global mode. The historical custom target used flat sequence positions; this campaign's shared HF target uses image mRoPE. Fresh same-engine batch-1 anchors are required, and historical output identity is not asserted.
- SAM uses independent pinned dynamic suffix automata. It preserves the three-copy repeated-phrase deletion and stopping rule, including acceptance-accounting rollback across earlier rounds.
- Recycling preserves adjacency proposals, updates from rejected draft logits, non-greedy cycle escapes, and its terminal repetition guard. Duplicate adjacency writes deterministically use the last occurrence, removing a CUDA duplicate-index race while retaining the upstream documented rule. Escape prefixes and replacement tokens are saved.
- Lookahead uses independent pinned hierarchical caches and preserves its released storage-order verification, which is not longest-path tree verification. A branching mask can make that rule differ from greedy. Such a path fails the performance gate; the implementation does not silently substitute a corrected algorithm. Caches are fresh per request/turn with complete conversation history reseeded, replacing historical cross-question shared cache state.

## Memory policy

The pinned HF Qwen does not provide `logits_to_keep`. A scoped output-head hook projects only the last prompt token for methods that do not use all prompt logits. It preserves full decoder hidden states and KV. Recycling retains full prompt logits because its adjacency algorithm consumes them. Every verification query retains all logits. Batch-1/2 diagnostic runs compare reduced and full prefill-head argmax on the actual GPU; numerical mismatches block promotion. Larger batches do not allocate the full diagnostic tensor. EAGLE-3 image masking is in-place on a newly allocated feature tensor; accepted-path cache gathering copies past KV only once into owned request tensors.

## Execution and evidence

The runner uses the historical system prompt, pixel limits, output cleanup, and per-question conversation histories. A cohort advances through conversation turns with a barrier; shorter conversations retire, and no new questions replace them. Preflight uses at least the requested number of distinct questions, with short/long image/prompt cases and a multi-turn question. Batch 64 preflight draws from `test` because `testmini` has only 60 questions.

`smoke` saves full forward traces and batched/serial raw IDs, and requires exact same-method batch/serial agreement before promotion. Batch 2 must show distinct images sharing a verification forward, unequal prompt lengths, a retiring request, and unequal acceptance lengths for speculative methods. An actual shared proposal is required; fallback greedy steps alone do not pass. Greedy divergence is rejected unless concrete saved evidence proves an inherited SAM/PLD stop or Recycling escape/stop; later conversation changes from those outputs are identified separately. Numerical divergence requires investigation rather than an automatic tolerance override. CPU tests use tiny random Qwen weights and are never reported as 7B GPU evidence.

`testmini` requires that method's same-configuration smoke validation. `full` additionally requires its batch-1 or batch-2 testmini validation. The sweep driver attempts independent implemented cells after failures, keeps unsupported cells blocked, and never infers larger-size OOMs from a smaller failure.

Each completed cohort is atomically persisted with a configuration identity and exact ID list. Recovery ignores incomplete temporary writes, reruns interrupted cohorts in full, and preserves original cohort membership. Different source, checkpoint, dataset, hardware, software, or decoding settings cannot silently reuse checkpoints. The GPU lock is OS-backed and releases on process exit. Status timestamps are Unix timestamps.

No GPU is provisioned, billing enabled, or remote VM started by these scripts. `--max-hours` bounds the driver process's runtime; it does not stop or pay for a cloud VM. The caller must use the authorized allocation and manage its lifecycle.
