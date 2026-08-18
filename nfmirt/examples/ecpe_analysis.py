"""Study 4: empirical ECPE analysis using validated tabular inputs."""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.common import (  # noqa: E402
    build_loaders,
    configure_replication,
    save_estimates,
    save_layer_parameters,
)
from examples.config import EMPIRICAL_CONFIG  # noqa: E402
from nfmirt import NFMIRT, item_mapping_from_frame  # noqa: E402


def _load_empirical_inputs(data_dir: Path):
    response_path = data_dir / "train.csv"
    q_path = data_dir / "Q.csv"
    missing = [str(path) for path in (response_path, q_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The empirical study requires the following files: " + ", ".join(missing)
        )

    responses = pd.read_csv(response_path)
    q_frame = pd.read_csv(q_path)
    required_columns = {"user_id", "item_id", "score"}
    missing_columns = required_columns.difference(responses.columns)
    if missing_columns:
        raise ValueError(f"train.csv is missing columns: {sorted(missing_columns)}.")

    mapping = item_mapping_from_frame(q_frame)
    n_students = int(responses["user_id"].max())
    n_items = int(responses["item_id"].max())
    n_dims = max(code for codes in mapping.values() for code in codes)
    expected_users = set(range(1, n_students + 1))
    expected_items = set(range(1, n_items + 1))
    if set(responses["user_id"]) != expected_users:
        raise ValueError("User IDs must be contiguous and one-based.")
    if set(responses["item_id"]) != expected_items:
        raise ValueError("Item IDs must be contiguous and one-based.")
    if set(mapping) != expected_items:
        raise ValueError("Q.csv must contain exactly one mapping for every item.")
    item_mapping_from_frame(q_frame, n_dims)
    return responses, q_frame, n_students, n_items, n_dims


def run_empirical(data_dir="data/ECPE_data", output_root="output/empirical"):
    """Fit NFMIRT to an ECPE response file and its Q mapping."""
    output_root = Path(output_root)
    responses, q_frame, n_students, n_items, n_dims = _load_empirical_inputs(
        Path(data_dir)
    )
    replication = EMPIRICAL_CONFIG["REPLICATION"]
    cor = EMPIRICAL_CONFIG["COR"]
    design = EMPIRICAL_CONFIG["DESIGN"]
    skew = EMPIRICAL_CONFIG["SKEW"]
    condition = f"ecpe_N{n_students}_J{n_items}_K{n_dims}"
    output_dir = output_root / condition / f"replication_{replication}"
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_replication(replication)
    train_loader, validation_loader = build_loaders(
        responses, q_frame, n_dims, seed=replication
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = NFMIRT(n_dims, n_items, n_students, seed=replication)

    start = time.perf_counter()
    best_epoch = model.train(
        train_loader,
        validation_loader,
        user_n=n_students,
        cor=cor,
        e=replication,
        k=n_dims,
        design=design,
        skew=skew,
        epoch=300,
        device=device,
        patience=10,
        lr=5e-3,
        run_name=condition,
        model_dir=output_root / "models",
        result_dir=output_root / "diagnostics",
    )
    elapsed = time.perf_counter() - start

    save_estimates(model, output_dir, "nfmirt")
    save_layer_parameters(model, output_dir / "layer_parameters.csv")
    pd.DataFrame([{"best_epoch": best_epoch, "seconds": elapsed}]).to_csv(
        output_dir / "timing.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="data/ECPE_data",
        help="Directory containing train.csv and Q.csv.",
    )
    parser.add_argument(
        "--output",
        default="output/empirical",
        help="Root directory for empirical outputs.",
    )
    args = parser.parse_args()
    run_empirical(data_dir=args.data_dir, output_root=args.output)


if __name__ == "__main__":
    main()
