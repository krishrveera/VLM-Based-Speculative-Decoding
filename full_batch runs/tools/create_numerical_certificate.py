"""Build a content-bound certificate from completed evidence; never change run status."""
import argparse
import json
from pathlib import Path

from artifacts import atomic_json
from numerical_evidence import build_certificate


def create(args):
    root = args.evidence_root.resolve(strict=True)
    directory = args.production_directory.resolve(strict=True)
    if not directory.is_relative_to(root):
        raise ValueError("Production artifacts must be inside the evidence root")
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text())
    identity = plan["identity"]
    original = json.loads((directory / "original_validation.json").read_text())
    certificate = build_certificate(
        identity, original, root, production_plan=plan_path,
        production_records=[directory / f"cohort_{index:04d}.json" for index in range(len(plan["cohorts"]))],
        fp32_smoke=args.fp32_smoke, bf16_oracles=args.bf16_oracles, fp32_oracles=args.fp32_oracles,
        bf16_method_smoke=getattr(args, "bf16_method_smoke", None))
    output = args.output or (root / "manifests" / "numerical-certificates" / directory.parents[1].name /
                             f"batch_{identity['batch_size']}" / f"{identity['method']}.json")
    if output.exists() and json.loads(output.read_text()) != certificate:
        raise ValueError("Refusing to overwrite a different existing certificate")
    atomic_json(output, certificate)
    print(f"VERIFIED_CERTIFICATE={output}")
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-directory", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--fp32-smoke", type=Path, required=True)
    parser.add_argument("--bf16-oracles", nargs=2, type=Path, required=True)
    parser.add_argument("--fp32-oracles", nargs=2, type=Path, required=True)
    parser.add_argument("--bf16-method-smoke", type=Path,
                        help="Full BF16 observed-method smoke report; required for Recycling and Lookahead")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    create(parse_args())
