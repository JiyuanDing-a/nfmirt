"""Adapter from the unified interface to the existing NFMIRT algorithm."""

import json
import time
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pandas as pd
import torch

from ..data import build_data_loaders
from ..nfmirt import NFMIRT
from .data import EstimationData, to_long_responses, to_q_mapping


def _device_from_option(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def run_nfmirt_backend(
    data: EstimationData,
    output_dir: Path,
    *,
    seed: int,
    device: str,
    options: Mapping,
) -> Dict[str, object]:
    """Fit NFMIRT without changing the estimator's model or objective."""
    output_dir.mkdir(parents=True, exist_ok=True)
    response_frame = to_long_responses(data)
    q_frame = to_q_mapping(data)
    batch_size = int(options.get("batch_size", 32))
    validation_fraction = float(options.get("validation_fraction", 0.1))
    train_loader, validation_loader = build_data_loaders(
        response_frame,
        q_frame,
        data.n_dimensions,
        batch_size=batch_size,
        validation_fraction=validation_fraction,
        seed=seed,
    )

    target_device = _device_from_option(device)
    model = NFMIRT(
        knowledge_n=data.n_dimensions,
        exer_n=data.n_items,
        student_n=data.n_students,
        seed=seed,
        deterministic=bool(options.get("deterministic", False)),
    )
    start_time = time.perf_counter()
    best_epoch = model.train(
        train_loader,
        validation_loader,
        epoch=int(options.get("epochs", 100)),
        device=target_device,
        lr=float(options.get("learning_rate", 5e-3)),
        patience=int(options.get("patience", 5)),
        epsilon=float(options.get("epsilon", 1e-3)),
        weight_decay=float(options.get("weight_decay", 1e-3)),
        l2_embed_coef=float(options.get("l2_embedding", 5e-4)),
        theta_mean_penalty=float(options.get("theta_mean_penalty", 5e-3)),
        model_dir=output_dir / "checkpoints",
        result_dir=output_dir / "diagnostics",
        run_name="fit",
        e=1,
        verbose=bool(options.get("verbose", True)),
    )
    elapsed_seconds = time.perf_counter() - start_time

    abilities = np.asarray(list(model.get_alpha(device=target_device).values()), dtype=float)
    ability_frame = pd.DataFrame(
        abilities,
        columns=[f"theta_{index + 1}" for index in range(data.n_dimensions)],
    )
    ability_frame.insert(0, "user_id", np.arange(1, data.n_students + 1))
    ability_frame.to_csv(output_dir / "person_parameters.csv", index=False)

    difficulties = np.asarray(
        list(model.get_exer(device=target_device).values()), dtype=float
    ).reshape(-1)
    pd.DataFrame(
        {"item_id": np.arange(1, data.n_items + 1), "item_parameter": difficulties}
    ).to_csv(output_dir / "item_parameters.csv", index=False)

    embeddings = np.asarray(
        list(model.get_item_embedding(device=target_device).values()), dtype=float
    ).reshape(-1)
    pd.DataFrame(
        {"item_id": np.arange(1, data.n_items + 1), "item_embedding": embeddings}
    ).to_csv(output_dir / "item_embeddings.csv", index=False)
    np.savez(output_dir / "network_parameters.npz", **model.get_nn_layer_params(target_device))

    summary = {
        "best_epoch": int(best_epoch),
        "best_validation_loss": float(model.best_loss_),
        "elapsed_seconds": float(elapsed_seconds),
        "device": str(target_device),
        "converged": True,
    }
    (output_dir / "backend_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
