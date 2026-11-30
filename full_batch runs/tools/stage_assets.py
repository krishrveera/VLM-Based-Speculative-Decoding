"""Resolve and stage only requested public checkpoints inside an allocated setup job."""
import argparse
import json
import os
import subprocess
from pathlib import Path

from artifacts import atomic_json


def stage(campaign, methods):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run heavy asset setup in a Slurm allocation")
    from huggingface_hub import HfApi, snapshot_download
    mapping = json.loads((Path(__file__).resolve().parents[1] / "checkpoint_map.json").read_text())
    output = campaign / "manifests" / "checkpoints.json"
    manifest = json.loads(output.read_text()) if output.exists() else {}
    api = HfApi()
    for name in methods:
        repo = mapping[name]
        if repo is None:
            continue
        if name in manifest and manifest[name]["repo_id"] != repo:
            raise ValueError("Checkpoint mapping changed")
        same_repo = {entry["revision"] for entry in manifest.values() if entry["repo_id"] == repo}
        if len(same_repo) > 1:
            raise ValueError(f"Conflicting pinned revisions for shared checkpoint repository {repo}")
        revision = next(iter(same_repo)) if same_repo else api.model_info(repo).sha
        manifest[name] = {"repo_id": repo, "revision": revision, "status": "downloading"}
        atomic_json(output, manifest)
        path = snapshot_download(repo, revision=revision, max_workers=4)
        manifest[name].update(status="ready", snapshot_path=path)
        atomic_json(output, manifest)
        print(f"Ready {name}: {repo}@{revision}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--methods", nargs="+", default=["target"])
    args = parser.parse_args()
    stage(args.campaign, args.methods)
