"""Study 2: mixtures of compensatory and non-compensatory items."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.common import (  # noqa: E402
    build_loaders,
    configure_replication,
    save_estimates,
    save_simulation_data,
)
from examples.config import STUDY2_CONFIGS  # noqa: E402
from nfmirt import NFMIRT, QMatrixGenerator  # noqa: E402


def _item_probability(theta, difficulty, q_vector, compensatory):
    """Return one item's response probabilities under the selected DGP."""
    measured_theta = theta[:, q_vector.astype(bool)]
    if compensatory:
        return expit(measured_theta.sum(axis=1) - difficulty)

    # A conjunctive item requires success on every measured dimension. The
    # item difficulty is shared equally across those dimension-level logits.
    dimension_difficulty = difficulty / measured_theta.shape[1]
    return expit(measured_theta - dimension_difficulty).prod(axis=1)


def generate_mixed_data(
    n_students,
    n_items,
    n_dims,
    non_compensatory_ratio,
    design="Mix",
    seed=None,
):
    """Generate compensatory and product-of-logistic response data."""
    if not 0 <= non_compensatory_ratio <= 1:
        raise ValueError("non_compensatory_ratio must be between 0 and 1.")
    rng = np.random.RandomState(seed)
    q_matrix = QMatrixGenerator(n_items, n_dims, design).generate()
    theta = rng.multivariate_normal(np.zeros(n_dims), np.eye(n_dims), n_students)
    difficulty = rng.randn(n_items)

    item_types = np.full(n_items, "compensatory", dtype=object)
    non_compensatory_count = int(round(n_items * non_compensatory_ratio))
    selected = rng.choice(n_items, non_compensatory_count, replace=False)
    item_types[selected] = "non_compensatory"

    probabilities = np.column_stack(
        [
            _item_probability(
                theta,
                difficulty[item_index],
                q_matrix[item_index],
                item_types[item_index] == "compensatory",
            )
            for item_index in range(n_items)
        ]
    )
    responses = rng.binomial(1, probabilities)

    for _ in range(100):
        zero_variance = np.flatnonzero(responses.var(axis=0) == 0)
        if zero_variance.size == 0:
            break
        for item_index in zero_variance:
            difficulty[item_index] = rng.randn()
            probabilities[:, item_index] = _item_probability(
                theta,
                difficulty[item_index],
                q_matrix[item_index],
                item_types[item_index] == "compensatory",
            )
            responses[:, item_index] = rng.binomial(
                1, probabilities[:, item_index]
            )
    if np.any(responses.var(axis=0) == 0):
        raise RuntimeError("Unable to generate variable responses for every item.")

    response_frame = pd.DataFrame(
        {
            "user_id": np.repeat(np.arange(1, n_students + 1), n_items),
            "item_id": np.tile(np.arange(1, n_items + 1), n_students),
            "score": responses.reshape(-1).astype(np.int8),
        }
    ).iloc[rng.permutation(n_students * n_items)].reset_index(drop=True)

    return {
        "y": responses,
        "theta": theta,
        "diff": difficulty,
        "Qmatrix": q_matrix,
        "train": response_frame,
        "Q": QMatrixGenerator(n_items, n_dims, design).to_dataframe(),
        "item_types": item_types,
    }


def run_study2(output_root="output/study2"):
    """Run all configured mixed-item simulation conditions."""
    output_root = Path(output_root)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for n_students, n_items, n_dims, cor, design, ratio, skew, reps in STUDY2_CONFIGS:
        condition = f"N{n_students}_J{n_items}_K{n_dims}_{design}_noncomp{ratio}"
        for replication in range(1, reps + 1):
            configure_replication(replication)
            output_dir = output_root / condition / f"replication_{replication}"
            data = generate_mixed_data(
                n_students,
                n_items,
                n_dims,
                ratio,
                design=design,
                seed=replication,
            )
            save_simulation_data(data, output_dir)
            pd.DataFrame(
                {
                    "item_id": np.arange(1, n_items + 1),
                    "item_type": data["item_types"],
                }
            ).to_csv(output_dir / "item_types.csv", index=False)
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
                patience=5,
                run_name=condition,
                model_dir=output_root / "models",
                result_dir=output_root / "diagnostics",
            )
            save_estimates(model, output_dir, "nfmirt")


if __name__ == "__main__":
    run_study2()
