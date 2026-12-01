"""Select ECPE regularization settings and fit a three-seed NFMIRT ensemble."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from tune_architecture import (
    EPSILON,
    MAX_EPOCHS,
    PATIENCE,
    NFMIRT,
    item_mapping_from_frame,
    make_loader,
    metric_values,
    predict,
    set_random_seed,
    set_theta_scale,
    split_response_data,
)
from nfmirt.runtime import write_csv
from nfmirt.settings import CROSS_VALIDATION


REGULARIZATION_CANDIDATES = (
    ("baseline", 1e-3, 5e-4, 5e-3),
    ("weight_decay_low", 5e-4, 5e-4, 5e-3),
    ("weight_decay_high", 2e-3, 5e-4, 5e-3),
    ("embedding_l2_low", 1e-3, 1e-4, 5e-3),
    ("embedding_l2_high", 1e-3, 1e-3, 5e-3),
    ("theta_mean_low", 1e-3, 5e-4, 1e-3),
    ("theta_mean_high", 1e-3, 5e-4, 1e-2),
)
SEED_OFFSETS = tuple(CROSS_VALIDATION["ensemble_seed_offsets"])


def fit_regularization_candidate(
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
    learning_rate,
    batch_size,
    theta_scale,
    name,
    weight_decay,
    l2_embed_coef,
    theta_mean_penalty,
):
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
        lr=learning_rate,
        weight_decay=weight_decay,
        l2_embed_coef=l2_embed_coef,
        theta_mean_penalty=theta_mean_penalty,
        model_dir=output_dir / "candidate_checkpoints",
        result_dir=output_dir / "candidate_training_logs",
        run_name=name,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    row = {
        "Fold": fold,
        "Candidate": name,
        "LearningRate": learning_rate,
        "BatchSize": batch_size,
        "ThetaScale": theta_scale,
        "WeightDecay": weight_decay,
        "L2EmbedCoef": l2_embed_coef,
        "ThetaMeanPenalty": theta_mean_penalty,
        "MaxEpochs": MAX_EPOCHS,
        "Patience": PATIENCE,
        "Epsilon": EPSILON,
        "BestEpoch": best_epoch,
        "StoppedEpoch": len(model.history_),
        "BestValidationLoss": model.best_loss_,
        "RuntimeSeconds": elapsed,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(result_path, pd.DataFrame([row]), index=False)
    return row


def run_fold(data_dir: Path, output_dir: Path, fold: int):
    metric_path = output_dir / f"metrics_regularized_ensemble_NFMIRT_fold{fold}.csv"
    prediction_path = output_dir / f"predictions_regularized_ensemble_NFMIRT_fold{fold}.csv"
    final_outputs = [
        metric_path,
        prediction_path,
        output_dir / f"seed_metrics_regularized_NFMIRT_fold{fold}.csv",
    ]
    for seed_number in range(1, len(SEED_OFFSETS) + 1):
        final_outputs.extend([
            output_dir / f"theta_regularized_NFMIRT_fold{fold}_seed{seed_number}.csv",
            output_dir / f"difficulty_regularized_NFMIRT_fold{fold}_seed{seed_number}.csv",
        ])
    if all(path.exists() for path in final_outputs):
        print(f"Skipping completed regularized ensemble fold {fold}")
        return

    base_seed = CROSS_VALIDATION["network_seed_base"] + fold
    assignments = pd.read_csv(output_dir / "ecpe_cv_assignments.csv")
    outer_train = assignments.loc[assignments["fold"] != fold].copy()
    outer_test = assignments.loc[assignments["fold"] == fold].copy()
    inner_train, validation = split_response_data(
        outer_train,
        validation_fraction=CROSS_VALIDATION["inner_validation_fraction"],
        seed=base_seed,
    )

    prior_path = (
        output_dir
        / "architecture_selection"
        / f"metrics_tuned_NFMIRT_fold{fold}.csv"
    )
    prior = pd.read_csv(prior_path).iloc[0]
    learning_rate = float(prior["LearningRate"])
    batch_size = int(prior["BatchSize"])
    theta_scale = float(prior["ThetaScale"])

    q_frame = pd.read_csv(data_dir / "Q.csv")
    mapping = item_mapping_from_frame(q_frame)
    dimensions = max(code for codes in mapping.values() for code in codes)
    n_person = int(assignments["user_id"].max())
    n_item = int(assignments["item_id"].max())
    device = torch.device("cpu")

    rows = []
    baseline_path = output_dir / "candidate_metrics" / f"fold{fold}_baseline.csv"
    if baseline_path.exists():
        rows.append(pd.read_csv(baseline_path, float_precision="round_trip").iloc[0].to_dict())
    else:
        baseline = {
            "Fold": fold,
            "Candidate": "baseline",
            "LearningRate": learning_rate,
            "BatchSize": batch_size,
            "ThetaScale": theta_scale,
            "WeightDecay": 1e-3,
            "L2EmbedCoef": 5e-4,
            "ThetaMeanPenalty": 5e-3,
            "MaxEpochs": MAX_EPOCHS,
            "Patience": PATIENCE,
            "Epsilon": EPSILON,
            "BestEpoch": int(prior["SelectedEpoch"]),
            "StoppedEpoch": np.nan,
            "BestValidationLoss": float(prior["BestValidationLoss"]),
            "RuntimeSeconds": 0.0,
        }
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(baseline_path, pd.DataFrame([baseline]), index=False)
        rows.append(baseline)

    for name, weight_decay, l2_embed_coef, theta_mean_penalty in REGULARIZATION_CANDIDATES[1:]:
        rows.append(
            fit_regularization_candidate(
                fold=fold,
                seed=base_seed,
                inner_train=inner_train,
                validation=validation,
                mapping=mapping,
                dimensions=dimensions,
                n_item=n_item,
                n_person=n_person,
                device=device,
                output_dir=output_dir,
                learning_rate=learning_rate,
                batch_size=batch_size,
                theta_scale=theta_scale,
                name=name,
                weight_decay=weight_decay,
                l2_embed_coef=l2_embed_coef,
                theta_mean_penalty=theta_mean_penalty,
            )
        )
    tuning = pd.DataFrame(rows).sort_values(
        ["BestValidationLoss", "StoppedEpoch", "Candidate"], na_position="last"
    )
    tuning.to_csv(output_dir / f"regularization_tuning_fold{fold}.csv", index=False)
    best = tuning.iloc[0]
    selected_epoch = int(best["BestEpoch"])

    test_loader = make_loader(outer_test, mapping, dimensions, batch_size=512)
    seed_probabilities = []
    seed_metric_rows = []
    total_refit_runtime = 0.0
    for seed_number, offset in enumerate(SEED_OFFSETS, start=1):
        refit_seed = base_seed + offset
        set_random_seed(refit_seed)
        full_train_loader = make_loader(
            outer_train,
            mapping,
            dimensions,
            batch_size=batch_size,
            shuffle=True,
            seed=refit_seed,
        )
        full_eval_loader = make_loader(
            outer_train, mapping, dimensions, batch_size=512
        )
        model = NFMIRT(dimensions, n_item, n_person, seed=refit_seed)
        set_theta_scale(model, theta_scale)
        start = time.perf_counter()
        refit_best_epoch = model.train(
            full_train_loader,
            full_eval_loader,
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
            lr=learning_rate,
            weight_decay=float(best["WeightDecay"]),
            l2_embed_coef=float(best["L2EmbedCoef"]),
            theta_mean_penalty=float(best["ThetaMeanPenalty"]),
            model_dir=output_dir / "final_checkpoints",
            result_dir=output_dir / "final_training_logs",
            run_name=f"regularized_fold{fold}_seed{seed_number}",
            verbose=False,
        )
        runtime = time.perf_counter() - start
        total_refit_runtime += runtime
        observed, probability = predict(model, test_loader, device)
        seed_probabilities.append(probability)
        seed_metric_rows.append(
            {
                "Fold": fold,
                "PredictionType": f"Seed{seed_number}",
                "Seed": refit_seed,
                "RefitBestEpoch": refit_best_epoch,
                "RuntimeSeconds": runtime,
                **metric_values(observed, probability),
            }
        )
        pd.DataFrame.from_dict(model.get_alpha(), orient="index").to_csv(
            output_dir / f"theta_regularized_NFMIRT_fold{fold}_seed{seed_number}.csv",
            index_label="user_id",
        )
        pd.DataFrame.from_dict(model.get_exer(), orient="index").to_csv(
            output_dir / f"difficulty_regularized_NFMIRT_fold{fold}_seed{seed_number}.csv",
            index_label="item_id",
        )

    ensemble_probability = np.mean(np.vstack(seed_probabilities), axis=0)
    ensemble_metrics = metric_values(observed, ensemble_probability)
    seed_metric_rows.append(
        {
            "Fold": fold,
            "PredictionType": "Ensemble",
            "Seed": np.nan,
            "RefitBestEpoch": selected_epoch,
            "RuntimeSeconds": total_refit_runtime,
            **ensemble_metrics,
        }
    )
    pd.DataFrame(seed_metric_rows).to_csv(
        output_dir / f"seed_metrics_regularized_NFMIRT_fold{fold}.csv", index=False
    )

    prediction_frame = outer_test[["user_id", "item_id", "score"]].copy()
    prediction_frame.columns = ["user_id", "item_id", "observed"]
    prediction_frame.insert(0, "Fold", fold)
    prediction_frame.insert(1, "Method", "Regularized NFMIRT ensemble")
    for seed_number, probability in enumerate(seed_probabilities, start=1):
        prediction_frame[f"probability_seed{seed_number}"] = probability
    prediction_frame["probability"] = ensemble_probability
    write_csv(prediction_path, prediction_frame, index=False)

    final_row = {
        "Fold": fold,
        "Method": "Regularized NFMIRT ensemble",
        "TestN": len(outer_test),
        "OuterTrainN": len(outer_train),
        "InnerTrainN": len(inner_train),
        "ValidationN": len(validation),
        "LearningRate": learning_rate,
        "BatchSize": batch_size,
        "ThetaScale": theta_scale,
        "WeightDecay": float(best["WeightDecay"]),
        "L2EmbedCoef": float(best["L2EmbedCoef"]),
        "ThetaMeanPenalty": float(best["ThetaMeanPenalty"]),
        "SelectedRegularization": best["Candidate"],
        "SelectedEpoch": selected_epoch,
        "BestValidationLoss": float(best["BestValidationLoss"]),
        "TuningRuntimeSeconds": float(tuning["RuntimeSeconds"].sum()),
        "RefitRuntimeSeconds": total_refit_runtime,
        "RuntimeSeconds": float(tuning["RuntimeSeconds"].sum()) + total_refit_runtime,
        **ensemble_metrics,
    }
    write_csv(metric_path, pd.DataFrame([final_row]), index=False)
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
    project_root = Path(__file__).resolve().parents[2]
    destination = args.output_dir.resolve()
    if project_root == destination or project_root in destination.parents:
        parser.error("Save results outside the source project")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold in (int(value) for value in args.folds.split(",")):
        run_fold(args.data_dir, args.output_dir, fold)


if __name__ == "__main__":
    main()
