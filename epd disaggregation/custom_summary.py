"""Rebuild the public scheduler tables without access to model outputs."""
import json
from pathlib import Path
import sys


def render(data):
    out = [f"# Custom C/D run `{data['run_id']}`", "",
           "C always drafts. D takes an ordinary target step at two or more outstanding images, counting queued and encoding images. "
           "Each request has its own draft KV and catch-up history.", "",
           "| Cell | OK / failed | Output tokens | Seconds | Tokens/s | TTFT ms | TPOT ms | E2E ms | Draft / skip | Resumes | Accepted |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    comparisons, waves = [], []
    for name, cell in data["cells"].items():
        s = cell["summary"]
        tpot = f"{s['tpot_ms']:.2f}" if s["tpot_ms"] is not None else "—"
        out.append(f"| {name} | {s['successful']} / {s['failed']} | {s['tokens']} | {s['seconds']:.3f} "
                   f"| {s['tokens_s']:.2f} | {s['ttft_ms']:.2f} | {tpot} | {s['e2e_ms']:.2f} "
                   f"| {s['drafts']} / {s['skips']} | {s['resumed']} | {s['accepted']} |")
        if "vs_C" in cell:
            comp = cell["vs_C"]
            comparisons.append(f"- {name[2:].capitalize()} had {comp['checked']-comp['changed']}/{comp['checked']} "
                               "exact token matches between C and D.")
        if name.endswith("burst"):
            for wave in s["waves"]:
                waves.append(f"| {name} | {wave['offset_s']*1000:.2f} | {wave['size']} | {wave['overlap']} "
                             f"| {wave['ttft_ms']:.2f} | {wave['max_ttft_ms']:.2f} |")
    out += ["", "Medians over requests. Resumes count returns to drafting after skipped steps. "
            "The client measures arrival to first or last committed token, including queue waits. "
            "Each accepted proposal and bonus share a timestamp.", "", "## Correctness", ""]
    for mode in ("C", "D"):
        comp = data["warmups"].get(mode+"-warmup", {}).get("vs_greedy")
        if comp:
            out.append(f"- {mode} matched custom greedy on {comp['checked']-comp['changed']}/{comp['checked']} warmups.")
    out.extend(comparisons)
    if waves:
        out += ["", "## Burst arrivals", "",
                "| Mode | Scheduled ms | Images | Overlap with prior generation | Median TTFT ms | Max TTFT ms |",
                "|---|---:|---:|---:|---:|---:|", *waves]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "summary.md").write_text(render(json.loads((folder / "pilot.json").read_bytes())), encoding="utf8")
