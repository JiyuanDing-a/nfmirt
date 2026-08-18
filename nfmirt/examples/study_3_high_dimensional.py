"""Study 3: high-dimensional NFMIRT simulation conditions."""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.common import (  # noqa: E402
    build_loaders,
    configure_replication,
    save_estimates,
    save_layer_parameters,
    save_simulation_data,
)
from examples.config import STUDY3_CONFIGS  # noqa: E402
from nfmirt import NFMIRT, simulate_data  # noqa: E402


def run_study3(output_root="output/study3"):
    """Run all configured high-dimensional simulation conditions."""
    output_root = Path(output_root)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for n_students, n_items, n_dims, cor, design, random_type, skew, reps in STUDY3_CONFIGS:
        condition = (
            f"N{n_students}_J{n_items}_K{n_dims}_cor{cor}_"
            f"{design}_{random_type}_skew{skew}"
        )
        for replication in range(1, reps + 1):
            configure_replication(replication)
            output_dir = output_root / condition / f"replication_{replication}"
            data = simulate_data(
                n_students,
                n_items,
                n_dims,
                design=design,
                cor=cor,
                skew=skew,
                random_type=random_type,
                seed=replication,
            )
            save_simulation_data(data, output_dir)
            train_loader, validation_loader = build_loaders(
                data["train"], data["Q"], n_dims, seed=replication
            )

            model = NFMIRT(n_dims, n_items, n_students, seed=replication)
            model.train(
                train_loader,
                validation_loader,
                user_n=n_students,
                cor=cor,
                e=replication,
                k=n_dims,
                design=design,
                skew=skew,
                epoch=100,
                device=device,
                patience=10,
                run_name=condition,
                model_dir=output_root / "models",
                result_dir=output_root / "diagnostics",
            )
            save_estimates(model, output_dir, "nfmirt")
            save_layer_parameters(model, output_dir / "layer_parameters.csv")


if __name__ == "__main__":
    run_study3()
