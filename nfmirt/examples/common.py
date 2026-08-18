"""Shared utilities for the reproducible example studies."""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from nfmirt import set_random_seed
from nfmirt.data import build_data_loaders


def build_loaders(
    responses: pd.DataFrame,
    q_frame: pd.DataFrame,
    knowledge_n: int,
    *,
    batch_size: int = 32,
    validation_fraction: float = 0.1,
    seed: int = 1,
):
    """Create reproducible training and validation loaders."""
    return build_data_loaders(
        responses,
        q_frame,
        knowledge_n,
        batch_size=batch_size,
        validation_fraction=validation_fraction,
        seed=seed,
    )


def configure_replication(seed: int) -> None:
    """Seed simulation and model training for one replication."""
    set_random_seed(seed)


def save_simulation_data(data: Dict, output_dir: Path) -> None:
    """Save common simulation inputs and ground-truth parameters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data["train"].to_csv(output_dir / "responses.csv", index=False)
    data["Q"].to_csv(output_dir / "q_mapping.csv", index=False)
    pd.DataFrame(data["y"]).to_csv(output_dir / "response_matrix.csv", index=False)
    pd.DataFrame(data["theta"]).to_csv(output_dir / "true_theta.csv", index=False)
    pd.DataFrame({"difficulty": data["diff"]}).to_csv(
        output_dir / "true_difficulty.csv", index=False
    )
    pd.DataFrame(data["Qmatrix"]).to_csv(output_dir / "q_matrix.csv", index=False)
    if "params" in data:
        np.savez(output_dir / "true_network_parameters.npz", **data["params"])


def save_estimates(model, output_dir: Path, model_label: str) -> None:
    """Save restored-best ability and effective-difficulty estimates."""
    pd.DataFrame.from_dict(model.get_alpha(), orient="index").to_csv(
        output_dir / f"theta_{model_label}.csv", index_label="user_id"
    )
    pd.DataFrame.from_dict(model.get_exer(), orient="index").to_csv(
        output_dir / f"difficulty_{model_label}.csv", index_label="item_id"
    )
    pd.DataFrame.from_dict(model.get_item_embedding(), orient="index").to_csv(
        output_dir / f"item_embedding_{model_label}.csv", index_label="item_id"
    )


def save_layer_parameters(model, output_path: Path) -> None:
    """Save element-level summaries of the fitted monotonic layers."""
    rows = []
    for name, parameter in model.get_nn_layer_params().items():
        values = np.asarray(parameter).reshape(-1)
        quartiles = np.percentile(values, [25, 50, 75])
        summary = {
            "minimum": values.min(),
            "maximum": values.max(),
            "mean": values.mean(),
            "standard_deviation": values.std(),
            "p25": quartiles[0],
            "p50": quartiles[1],
            "p75": quartiles[2],
            "shape": str(np.asarray(parameter).shape),
        }
        rows.extend(
            {
                "parameter": name,
                "element_index": index,
                "value": value,
                **summary,
            }
            for index, value in enumerate(values)
        )
    pd.DataFrame(rows).to_csv(output_path, index=False)
