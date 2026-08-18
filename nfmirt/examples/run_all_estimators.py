"""Fit all five manuscript estimators through the unified interface."""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nfmirt import SUPPORTED_METHODS, run_estimator  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", default="data/response_matrix.csv")
    parser.add_argument("--q-matrix", default="data/q_matrix.csv")
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        default="outputs/all_estimators",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rscript", default=os.environ.get("R_SCRIPT", "Rscript"))
    parser.add_argument("--reticulate-python")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    for method in SUPPORTED_METHODS:
        method_directory = method.lower().replace("-", "_")
        print(f"Running {method}...")
        run_estimator(
            method,
            args.responses,
            args.q_matrix,
            output_root / method_directory,
            seed=args.seed,
            device=args.device,
            rscript=args.rscript,
            reticulate_python=args.reticulate_python,
        )


if __name__ == "__main__":
    main()
