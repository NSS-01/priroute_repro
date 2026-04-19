from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_OUTPUTS = (
    ROOT / "data" / "processed" / "priroute_reference_sessions.jsonl",
    ROOT / "outputs" / "reproduction" / "logs" / "reproduction.log",
    ROOT / "outputs" / "reproduction" / "artifacts" / "priroute_benchmark.json",
    ROOT
    / "outputs"
    / "reproduction"
    / "artifacts"
    / "priroute_extended_benchmark.json",
    ROOT / "outputs" / "reproduction" / "artifacts" / "priroute_vs_prism.json",
    ROOT / "outputs" / "reproduction" / "tables" / "priroute_main_results_table.tex",
    ROOT / "outputs" / "reproduction" / "tables" / "priroute_model_pairs_table.tex",
    ROOT
    / "outputs"
    / "reproduction"
    / "tables"
    / "priroute_component_microbenchmark_table.tex",
    ROOT / "outputs" / "reproduction" / "tables" / "priroute_ablation_table.tex",
    ROOT / "outputs" / "reproduction" / "tables" / "priroute_domainwise_table.tex",
    ROOT / "outputs" / "reproduction" / "tables" / "priroute_attack_table.tex",
    ROOT / "outputs" / "reproduction" / "tables" / "priroute_vs_prism_table.tex",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the PriRoute reproduction package."
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip the unit-test step.",
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip rerunning the artifact pipeline.",
    )
    return parser.parse_args()


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def _verify_outputs() -> None:
    missing = [path for path in REQUIRED_OUTPUTS if not path.exists()]
    if missing:
        missing_list = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(f"Missing expected reproduction outputs:\n{missing_list}")


def main() -> None:
    args = parse_args()

    if not args.skip_tests:
        print("[verify] running unit tests")
        _run([sys.executable, "-m", "unittest", "tests.test_benchmark"])

    if not args.skip_pipeline:
        print("[verify] running artifact pipeline")
        _run([sys.executable, "scripts/run_priroute_reproduction.py"])

    print("[verify] checking expected outputs")
    _verify_outputs()
    print("[verify] reproduction package is ready")


if __name__ == "__main__":
    main()
