from __future__ import annotations

import argparse
import contextlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from priroute.core.config import load_dotenv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log-path",
        default=str(ROOT / "outputs" / "reproduction" / "logs" / "reproduction.log"),
    )
    return parser.parse_args()


def _load_script(module_name: str, script_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    load_dotenv(ROOT / "config" / "priroute.env")
    load_dotenv(ROOT / "config" / ".env")
    load_dotenv(ROOT / "priroute.env")
    load_dotenv(ROOT / ".env")
    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_script = _load_script(
        "build_priroute_reference_dataset",
        ROOT / "scripts" / "build_priroute_reference_dataset.py",
    )
    artifact_script = _load_script(
        "generate_priroute_artifacts",
        ROOT / "scripts" / "generate_priroute_artifacts.py",
    )

    with log_path.open("w", encoding="utf-8") as handle:
        with contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            print("[priroute-reproduction] starting artifact pipeline")
            original_argv = sys.argv
            try:
                sys.argv = ["build_priroute_reference_dataset.py"]
                dataset_script.main()
                sys.argv = ["generate_priroute_artifacts.py"]
                artifact_script.main()
            finally:
                sys.argv = original_argv
            print("[priroute-reproduction] finished artifact pipeline")

    print(f"Saved PriRoute reproduction log to {log_path}")


if __name__ == "__main__":
    main()
