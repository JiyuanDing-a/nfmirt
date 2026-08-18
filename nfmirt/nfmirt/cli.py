"""Command-line interface for the NFMIRT comparison estimators."""

import argparse
import os
from pathlib import Path

from .estimation import SUPPORTED_METHODS, canonical_method_name, run_estimator
from .estimation.registry import METHOD_SPECS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nfmirt",
        description="Run the estimation methods compared in the NFMIRT study.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-methods", help="List the available estimators.")

    fit_parser = subparsers.add_parser("fit", help="Fit one estimator.")
    fit_parser.add_argument("--method", required=True)
    fit_parser.add_argument("--responses", default="data/response_matrix.csv")
    fit_parser.add_argument("--q-matrix", default="data/q_matrix.csv")
    fit_parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        default="outputs/fit",
        help="Result directory (default: outputs/fit).",
    )
    fit_parser.add_argument("--seed", type=int, default=2026)
    fit_parser.add_argument("--device", default="auto")
    fit_parser.add_argument(
        "--rscript",
        default=os.environ.get("R_SCRIPT", "Rscript"),
        help="Rscript executable; defaults to R_SCRIPT or Rscript on PATH.",
    )
    fit_parser.add_argument("--reticulate-python")
    fit_parser.add_argument("--epochs", type=int, default=100)
    fit_parser.add_argument("--batch-size", type=int, default=32)
    fit_parser.add_argument("--validation-fraction", type=float, default=0.1)
    fit_parser.add_argument("--learning-rate", type=float, default=5e-3)
    fit_parser.add_argument("--patience", type=int, default=5)
    fit_parser.add_argument("--epsilon", type=float, default=1e-3)
    fit_parser.add_argument("--weight-decay", type=float, default=1e-3)
    fit_parser.add_argument("--l2-embedding", type=float, default=5e-4)
    fit_parser.add_argument("--theta-mean-penalty", type=float, default=5e-3)
    fit_parser.add_argument("--vae-epochs", type=int, default=50)
    fit_parser.add_argument("--vae-batch-size", type=int, default=32)
    fit_parser.add_argument("--vae-validation-fraction", type=float, default=0.15)
    return parser


def main(argv=None) -> int:
    """Run the command-line interface."""
    args = _build_parser().parse_args(argv)
    if args.command == "list-methods":
        for method in SUPPORTED_METHODS:
            print(f"{method}: {METHOD_SPECS[method].description}")
        return 0

    method = canonical_method_name(args.method)
    if method == "NFMIRT":
        options = {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_fraction": args.validation_fraction,
            "learning_rate": args.learning_rate,
            "patience": args.patience,
            "epsilon": args.epsilon,
            "weight_decay": args.weight_decay,
            "l2_embedding": args.l2_embedding,
            "theta_mean_penalty": args.theta_mean_penalty,
        }
    elif method == "VAE-MIRT":
        options = {
            "vae_epochs": args.vae_epochs,
            "vae_batch_size": args.vae_batch_size,
            "vae_validation_fraction": args.vae_validation_fraction,
        }
    else:
        options = {}
    metadata = run_estimator(
        method,
        Path(args.responses),
        Path(args.q_matrix),
        Path(args.output_dir),
        seed=args.seed,
        device=args.device,
        rscript=args.rscript,
        reticulate_python=args.reticulate_python,
        options=options,
    )
    print(f"Completed {metadata['method']}. Results: {metadata['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
