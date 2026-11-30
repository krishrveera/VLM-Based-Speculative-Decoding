# Implementation status and limits

## Implemented target path

`tools/engine.py` runs real batched Hugging Face Qwen2.5-VL target forwards for greedy and PLD. Each row owns its prompt, generated IDs, stop state, logical mRoPE positions, acceptance counts, and compact KV tensors. Prior caches are left-padded; variable verification queries are right-padded and masked. After verification only the committed prefix is retained, separately for each request. Finished requests leave the next forward.

This is a new correctness-first execution path. It packs and copies caches every round; those costs are measured and may materially reduce performance. It is not an optimized serving engine and results must not be presented as the best attainable batching performance of either algorithm. Fresh batch-1 runs are required.

PLD preserves the pinned implementation's latest matching 4-gram lookup, maximum 10-token proposal, image-token exclusion, greedy prefix verification, and explicit repetitive-tail guard. The guard remains labeled `upstream_pld_repetition_guard` and can make outputs differ from ordinary greedy. Verification combines the pending token and proposal into a single causal target forward, rather than upstream's two calls. EOS is truncated at the first stop token and acceptance counts only emitted draft tokens; corrections and bonus tokens are excluded. These are documented changes, not a claim of byte-identical upstream execution. Smoke validation blocks promotion if same-path greedy or serial output differs.

Draft-only and verification-only timings are currently unavailable (`null`). Total wall time includes all copying, packing, CPU proposal work, and GPU work. TPOT is elapsed time from first to last emitted token divided by subsequent token count; speculative tokens committed in a round share a timestamp. It is not a distribution of individual inter-token latencies.

## Remaining method ports

The audit is reproducible with `python tools/audit_upstream.py /path/to/MMSpec --out upstream_audit.json`. Evidence is pinned to commit `2904868`; line references are stored in the JSON.

- ViSpec: request-zero candidate gathering, one scalar acceptance length, model-level tree mask, batch-1 KV allocation, and shared drafter KV reset. A port must preserve visual compression and draft-tree proposal logic while separating those states.
- EAGLE-1 and EAGLE-2: request-zero tree verification, batch-1 KV allocation, scalar cache cursors and acceptance, and model-level masks. Preserve EAGLE-1's proposal structure and EAGLE-2's dynamic tree construction; one cannot substitute for the other.
- EAGLE-3: request-zero candidate selection, batch-1 cache, and a different hidden-feature drafter. Its low historical acceptance and model-type warning remain unresolved; the warning alone does not prove the cause.
- Medusa: request-zero candidate gathering, tree retrieval, auxiliary head outputs and shared cache state need per-request handling. Preserve the released Medusa checkpoint and head/tree semantics.
- MSD: both verification paths select request zero and use a single cache cursor. Preserve multimodal embedding/draft handling and account for vision work in the common timing region.
- Lookahead: a single model-owned lookahead cache, request-zero hierarchy lookup and one valid-path cache update. Each request needs an independent lookahead state and verification tree.
- Recycling: explicit batch-1 assertion, request-zero proposal and anti-loop history, plus shared tree/cache updates. Preserve its recycling proposal state and record inherited stopping behavior.
- SAM: explicit batch-1 assertion, request-zero suffix-automaton history, and a scalar cache cursor. Preserve separate automata and cache rollback per request.

These nine methods are blocked by substantial implementation work, not observed OOMs. None is reported as batched or measured. The requested greedy/ViSpec/EAGLE-1 batch-2 pilot is therefore still incomplete.

## Execution and evidence

The runner uses the historical system prompt, pixel limits, output cleanup, and per-question conversation histories. A cohort advances through conversation turns with a barrier; shorter conversations retire, and no new questions replace them. Preflight uses at least the requested number of distinct questions, with short/long image/prompt cases and a multi-turn question. Batch 64 preflight draws from `test` because `testmini` has only 60 questions.

`smoke` saves full forward traces and batched/serial raw IDs, and requires exact token agreement before promotion. PLD additionally requires a shared forward with an actual proposal; a batch of fallback greedy steps alone does not pass. GPU numerical divergence requires investigation rather than an automatic tolerance override. CPU tests use tiny random Qwen weights and are never reported as 7B GPU evidence.

`testmini` requires that method's same-configuration smoke validation. `full` additionally requires its batch-1 or batch-2 testmini validation. The sweep driver attempts independent implemented cells after failures, keeps unsupported cells blocked, and never infers larger-size OOMs from a smaller failure.

Each completed cohort is atomically persisted with a configuration identity and exact ID list. Recovery ignores incomplete temporary writes, reruns interrupted cohorts in full, and preserves original cohort membership. Different source, checkpoint, dataset, hardware, software, or decoding settings cannot silently reuse checkpoints. The GPU lock is OS-backed and releases on process exit. Status timestamps are Unix timestamps.

No GPU is provisioned, billing enabled, or remote VM started by these scripts. `--max-hours` bounds the driver process's runtime; it does not stop or pay for a cloud VM. The caller must use the authorized allocation and manage its lifecycle.
