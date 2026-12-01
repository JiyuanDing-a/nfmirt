"""Select NFMIRT hyperparameters using the prepared ECPE folds."""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nfmirt.ecpe_model import (
    NFMIRT,
    item_mapping_from_frame,
    set_random_seed,
    split_response_data,
    transform,
)
from nfmirt.runtime import write_csv
from nfmirt.settings import CROSS_VALIDATION


LEARNING_RATES = (0.001, 0.0025, 0.005)
MAX_EPOCHS = 50
PATIENCE = 6
EPSILON = 1e-4


def set_theta_scale(model: NFMIRT, scale: float) -> None:
    """Set the ability bound while leaving the item bound fixed."""
    model.nirt_net.theta_scale = float(scale)

    def constrained_theta(network, user_id):
        return torch.tanh(network.a(user_id)) * network.theta_scale

    model.nirt_net.constrained_theta = types.MethodType(
        constrained_theta, model.nirt_net
    )


def make_loader(
    frame, mapping, dimensions, *, batch_size, shuffle=False, seed=None
):
    return transform(
        frame["user_id"].to_numpy(),
        frame["item_id"].to_numpy(),
        mapping,
        frame["score"].to_numpy(),
        batch_size=batch_size,
        knowledge_n=dimensions,
        shuffle=shuffle,
        seed=seed,
    )


def predict(model, loader, device):
    model.nirt_net = model.nirt_net.to(device)
    model.nirt_net.eval()
    observed, probability = [], []
    with torch.no_grad():
        for user_id, item_id, knowledge_emb, target in loader:
            logits = model.nirt_net.logits(
                user_id.to(device), item_id.to(device), knowledge_emb.to(device)
            )
            observed.extend(target.numpy().tolist())
            probability.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(observed, dtype=float), np.asarray(probability, dtype=float)


def auc_rank(y, p):
    ranks = pd.Series(p).rank(method="average").to_numpy()
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metric_values(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return {
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "ACC": float(np.mean((p >= 0.5) == y)),
        "AUC": auc_rank(y, p),
        "LogLoss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "MeanProbability": float(p.mean()),
        "ProbabilitySD": float(p.std()),
    }


def config_name(lr, batch_size, theta_scale):
    lr_text = str(lr).replace(".", "p")
    scale_text = str(theta_scale).replace(".", "p")
    return f"lr{lr_text}_batch{batch_size}_scale{scale_text}"


def fit_candidate(
    *,
    fold,
    seed,
    inner_train,
    validation,
    mapping,
    dimensions,
    n_item,
    n_person,
    device,
    output_dir,
    lr,
    batch_size,
    theta_scale,
):
    name = config_name(lr, batch_size, theta_scale)
    result_path = output_dir / "candidate_metrics" / f"fold{fold}_{name}.csv"
    if result_path.exists():
        return pd.read_csv(result_path, float_precision="round_trip").iloc[0].to_dict()

    set_random_seed(seed)
    train_loader = make_loader(
        inner_train,
        mapping,
        dimensions,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    validation_loader = make_loader(
        validation, mapping, dimensions, batch_size=512
    )
    model = NFMIRT(dimensions, n_item, n_person, seed=seed)
    set_theta_scale(model, theta_scale)
    start = time.perf_counter()
    best_epoch = model.train(
        train_loader,
        validation_loader,
        user_n=n_person,
        cor=0.0,
        e=fold,
        k=dimensions,
        design="Mix",
        skew=0.0,
        epoch=MAX_EPOCHS,
        device=device,
        patience=PATIENCE,
        epsilon=EPSILON,
        lr=lr,
        model_dir=output_dir / "candidate_checkpoints",
        result_dir=output_dir / "candidate_training_logs",
        run_name=name,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    row = {
        "Fold": fold,
        "Config": name,
        "LearningRate": lr,
        "BatchSize": batch_size,
        "ThetaScale": theta_scale,
        "MaxEpochs": MAX_EPOCHS,
        "Patience": PATIENCE,
        "Epsilon": EPSILON,
        "BestEpoch": best_epoch,
        "StoppedEpoch": len(model.history_),
        "BestValidationLoss": model.best_loss_,
        "FinalLearningRate": float(model.history_.iloc[-1]["learning_rate"]),
        "RuntimeSeconds": elapsed,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(result_path, pd.DataFrame([row]), index=False)
    return row


def run_fold(data_dir: Path, output_dir: Path, fold: int):
    final_metric_path = output_dir / f"metrics_tuned_NFMIRT_fold{fold}.csv"
    final_prediction_path = output_dir / f"predictions_tuned_NFMIRT_fold{fold}.csv"
    final_outputs = (
        final_metric_path,
        final_prediction_path,
        output_dir / f"theta_tuned_NFMIRT_fold{fold}.csv",
        output_dir / f"difficulty_tuned_NFMIRT_fold{fold}.csv",
    )
    if all(path.exists() for path in final_outputs):
        print(f"Skipping completed tuned fold {fold}")
        return

    seed = CROSS_VALIDATION["network_seed_base"] + fold
    assignments = pd.read_csv(output_dir / "ecpe_cv_assignments.csv")
    outer_train = assignments.loc[assignments["fold"] != fold].copy()
    outer_test = assignments.loc[assignments["fold"] == fold].copy()
    inner_train, validation = split_response_data(
        outer_train, validation_fraction=CROSS_VALIDATION["inner_validation_fraction"], seed=seed
    )

    q_frame = pd.read_csv(data_dir / "Q.csv")
    mapping = item_mapping_from_frame(q_frame)
    dimensions = max(code for codes in mapping.values() for code in codes)
    n_person = int(assignments["user_id"].max())
    n_item = int(assignments["item_id"].max())
    device = torch.device("cpu")

    rows = []
    # Select a learning rate at batch size 32 and ability bound 4.
    for lr in LEARNING_RATES:
        rows.append(
            fit_candidate(
                fold=fold,
                seed=seed,
                inner_train=inner_train,
                validation=validation,
                mapping=mapping,
                dimensions=dimensions,
                n_item=n_item,
                n_person=n_person,
                device=device,
                output_dir=output_dir,
                lr=lr,
                batch_size=32,
                theta_scale=4.0,
            )
        )
    best_stage1_lr = float(
        pd.DataFrame(rows).sort_values("BestValidationLoss").iloc[0]["LearningRate"]
    )
    # Compare batch sizes and ability bounds at the selected learning rate.
    for batch_size, theta_scale in ((64, 4.0), (32, 5.0), (64, 5.0)):
        rows.append(
            fit_candidate(
                fold=fold,
                seed=seed,
                inner_train=inner_train,
                validation=validation,
                mapping=mapping,
                dimensions=dimensions,
                n_item=n_item,
                n_person=n_person,
                device=device,
                output_dir=output_dir,
                lr=best_stage1_lr,
                batch_size=batch_size,
                theta_scale=theta_scale,
            )
        )
    tuning = pd.DataFrame(rows).sort_values(
        ["BestValidationLoss", "StoppedEpoch", "Config"]
    )
    tuning.to_csv(output_dir / f"tuning_results_fold{fold}.csv", index=False)
    best = tuning.iloc[0]

    selected_lr = float(best["LearningRate"])
    selected_batch = int(best["BatchSize"])
    selected_scale = float(best["ThetaScale"])
    selected_epoch = int(best["BestEpoch"])
    final_seed = seed
    set_random_seed(final_seed)
    full_train_loader = make_loader(
        outer_train,
        mapping,
        dimensions,
        batch_size=selected_batch,
        shuffle=True,
        seed=final_seed,
    )
    full_evaluation_loader = make_loader(
        outer_train, mapping, dimensions, batch_size=512
    )
    test_loader = make_loader(outer_test, mapping, dimensions, batch_size=512)
    model = NFMIRT(dimensions, n_item, n_person, seed=final_seed)
    set_theta_scale(model, selected_scale)
    refit_start = time.perf_counter()
    refit_epoch = model.train(
        full_train_loader,
        full_evaluation_loader,
        user_n=n_person,
        cor=0.0,
        e=fold,
        k=dimensions,
        design="Mix",
        skew=0.0,
        epoch=selected_epoch,
        device=device,
        patience=max(PATIENCE, selected_epoch + 1),
        epsilon=EPSILON,
        lr=selected_lr,
        model_dir=output_dir / "final_checkpoints",
        result_dir=output_dir / "final_training_logs",
        run_name=f"tuned_fullrefit_fold{fold}",
        verbose=False,
    )
    refit_runtime = time.perf_counter() - refit_start
    observed, probability = predict(model, test_loader, device)

    prediction_frame = outer_test[["user_id", "item_id", "score"]].copy()
    prediction_frame.columns = ["user_id", "item_id", "observed"]
    prediction_frame.insert(0, "Fold", fold)
    prediction_frame.insert(1, "Method", "Tuned NFMIRT")
    prediction_frame["probability"] = probability
    write_csv(final_prediction_path, prediction_frame, index=False)

    final_row = {
        "Fold": fold,
        "Method": "Tuned NFMIRT",
        "TestN": len(outer_test),
        "OuterTrainN": len(outer_train),
        "InnerTrainN": len(inner_train),
        "ValidationN": len(validation),
        "LearningRate": selected_lr,
        "BatchSize": selected_batch,
        "ThetaScale": selected_scale,
        "MaxEpochs": MAX_EPOCHS,
        "Patience": PATIENCE,
        "Epsilon": EPSILON,
        "SelectedEpoch": selected_epoch,
        "RefitBestEpoch": refit_epoch,
        "BestValidationLoss": float(best["BestValidationLoss"]),
        "TuningRuntimeSeconds": float(tuning["RuntimeSeconds"].sum()),
        "RefitRuntimeSeconds": refit_runtime,
        "RuntimeSeconds": float(tuning["RuntimeSeconds"].sum()) + refit_runtime,
        **metric_values(observed, probability),
    }
    pd.DataFrame.from_dict(model.get_alpha(), orient="index").to_csv(
        output_dir / f"theta_tuned_NFMIRT_fold{fold}.csv", index_label="user_id"
    )
    pd.DataFrame.from_dict(model.get_exer(), orient="index").to_csv(
        output_dir / f"difficulty_tuned_NFMIRT_fold{fold}.csv", index_label="item_id"
    )
    write_csv(final_metric_path, pd.DataFrame([final_row]), index=False)
    print(pd.DataFrame([final_row]).to_string(index=False))


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--folds", default=",".join(map(str, range(1, CROSS_VALIDATION["folds"] + 1)))
    )
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if PROJECT_ROOT == destination or PROJECT_ROOT in destination.parents:
        parser.error("Save results outside the source project")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold in (int(value) for value in args.folds.split(",")):
        run_fold(args.data_dir, args.output_dir, fold)


if __name__ == "__main__":
    main()
