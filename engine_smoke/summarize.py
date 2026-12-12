"""Summarize smoke-test results against the same engine's greedy run.

usage: python summarize.py <results dir>
"""
import glob
import json
import os
import sys


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare(run, base):
    """Exact-match rate and mean shared-prefix fraction vs greedy, by token IDs (text if IDs missing)."""
    same, prefix_frac = 0, []
    for s, g in zip(run["samples"], base["samples"]):
        a, b = s.get("token_ids"), g.get("token_ids")
        if a is None or b is None:
            a, b = s["text"], g["text"]
        same += a == b
        prefix_frac.append(common_prefix(a, b) / max(len(b), 1))
    n = len(base["samples"])
    return same / n, sum(prefix_frac) / n


def main(rdir):
    results = {}
    for path in sorted(glob.glob(os.path.join(rdir, "*.json"))):
        r = json.load(open(path))
        results[(r["engine"], r["config"])] = r

    for engine in ("vllm", "sglang"):
        base = results.get((engine, "greedy"))
        print(f"\n=== {engine} ===")
        print(f"{'config':12} {'starts':>6} {'runs':>5} {'acc/step':>8} {'b1 tok/s':>9} {'b1 x':>6} "
              f"{'all tok/s':>9} {'all x':>6} {'b1 same':>8} {'b1 prefix':>9} {'len ratio':>9}")
        for (eng, cfg), r in sorted(results.items()):
            if eng != engine:
                continue
            seq, allr = r.get("sequential"), r.get("all_at_once")
            if not r.get("start_ok") or not seq:
                err = (r.get("error") or "").strip().splitlines()
                print(f"{cfg:12} {str(bool(r.get('start_ok'))):>6} {'no':>5}  "
                      f"ERROR: {err[-1][:150] if err else '?'}")
                continue
            acc = seq.get("accepted_per_step")
            runs = "yes" if allr else "b1"
            line = f"{cfg:12} {'yes':>6} {runs:>5} {acc if acc is None else round(acc, 2)!s:>8} " \
                   f"{seq['tokens_per_s']:9.1f} "
            if base and base.get("run_ok"):
                bs, ba = base["sequential"], base["all_at_once"]
                same, pref = compare(seq, bs)
                all_tps = f"{allr['tokens_per_s']:9.1f} {allr['tokens_per_s'] / ba['tokens_per_s']:6.2f}" \
                    if allr else f"{'crashed':>9} {'-':>6}"
                line += (f"{seq['tokens_per_s'] / bs['tokens_per_s']:6.2f} {all_tps} {same:8.0%} {pref:9.0%} "
                         f"{seq['output_tokens'] / bs['output_tokens']:9.2f}")
            print(line)
        if base and base.get("run_ok"):
            pt = [s["prompt_tokens"] for s in base["sequential"]["samples"] if s["prompt_tokens"]]
            if pt:
                print(f"  greedy mean prompt tokens: {sum(pt) / len(pt):.0f}")
            # control: how often greedy matches itself when only the batching changes
            same, pref = compare(base["all_at_once"], base["sequential"])
            print(f"  control: greedy one-at-a-time vs all-at-once identical {same:.0%}, "
                  f"shared prefix {pref:.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
