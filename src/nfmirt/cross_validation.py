"""Generate and fit the five-fold ECPE response-level analysis."""

import argparse
import ast
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from .data import PreparedData
from .metrics import prediction_metrics
from .runtime import METHODS, ROOT, environment, fresh_output, sha256, write_csv, write_json
from .settings import CROSS_VALIDATION, STUDIES

FOLDS = tuple(range(1, CROSS_VALIDATION["folds"] + 1))


def prepare(output: Path, rscript: str):
    inputs = PreparedData(ROOT / "data/ecpe")
    case = inputs.cases[0]
    for name in case["files"]:
        inputs.frame(case, name)
    output = fresh_output(output)
    data = output / "data"
    shutil.copytree(inputs.directory, data)
    subprocess.run(
        [rscript, "--vanilla", str(ROOT / "R/cv/prepare.R"), str(data), str(output)],
        check=True,
    )
    write_json(output / "run.json", {
        "operation": "ECPE_five_fold_analysis", "folds": len(FOLDS),
        "assignment_sha256": sha256(output / "ecpe_cv_assignments.csv"),
        "inputs": {name: sha256(data / name) for name in case["files"]},
        "software": environment(),
    })


def check_run(output: Path):
    output = output.resolve()
    if ROOT == output or ROOT in output.parents:
        raise ValueError("Cross-validation results must remain outside the source project")
    marker = json.loads((output / "run.json").read_text())
    if marker["operation"] != "ECPE_five_fold_analysis":
        raise ValueError("Invalid cross-validation run directory")
    if sha256(output / "ecpe_cv_assignments.csv") != marker["assignment_sha256"]:
        raise ValueError("Fold assignments have changed")
    for name, digest in marker["inputs"].items():
        if sha256(output / "data" / name) != digest:
            raise ValueError("ECPE inputs have changed")


def _fixed_nfmirt_run(output: Path, previous: dict) -> dict:
    """Persist data-independent fold seeds and the predefined training settings."""
    configuration = CROSS_VALIDATION["nfmirt"].copy()
    specification = {
        "protocol": "fixed_configuration_single_model",
        "configuration": configuration,
        "assignment_sha256": sha256(output / "ecpe_cv_assignments.csv"),
        "source_checksums": {name: sha256(Path(__file__).with_name(name))
                             for name in ("cross_validation.py", "model.py")},
    }
    path = output / "fixed_NFMIRT_run.json"
    if path.exists():
        record = json.loads(path.read_text())
        if any(record.get(key) != value for key, value in specification.items()):
            raise ValueError("Fixed NFMIRT settings or inputs changed; prepare a new CV run")
        seeds = record.get("seeds", {})
        if (set(seeds) != {str(fold) for fold in FOLDS}
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds.values())
                or len(set(seeds.values())) != len(FOLDS)):
            raise ValueError("Invalid recorded NFMIRT fold seeds")
        return record
    if previous or any(output.glob("predictions_NFMIRT_fold*.csv")):
        raise ValueError("Existing NFMIRT results use another protocol; prepare a new CV run")
    seeds = {}
    for fold in FOLDS:
        seed = secrets.randbits(32)
        while seed in seeds.values():
            seed = secrets.randbits(32)
        seeds[str(fold)] = seed
    record = {**specification, "seeds": seeds}
    write_json(path, record)
    return record


def _completed_fixed_nfmirt_fold(output: Path, assignments: pd.DataFrame, fold: int, run: dict) -> bool:
    """Validate the provenance and integrity of a completed fixed-configuration fit."""
    path = output / f"fit_fixed_NFMIRT_fold{fold}.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    prediction = output / f"predictions_NFMIRT_fold{fold}.csv"
    expected = {
        "method": "NFMIRT", "fold": fold, "seed": run["seeds"][str(fold)],
        "configuration": run["configuration"], "protocol": run["protocol"],
        "epochs": run["configuration"]["epochs"],
    }
    flags = ("hyperparameter_search", "ensemble", "early_stopping", "learning_rate_schedule")
    if (any(record.get(key) != value for key, value in expected.items())
            or any(record.get(key) is not False for key in flags)
            or not prediction.exists() or record.get("prediction_sha256") != sha256(prediction)):
        raise ValueError("Completed fixed NFMIRT fit changed")
    _prediction_frame(prediction, assignments, fold)
    return True


def _fit_fixed_nfmirt_fold(output: Path, assignments: pd.DataFrame, fold: int, run: dict):
    """Fit one model for a fixed epoch count without validation-based choices."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from .model import NFMIRT

    configuration = run["configuration"]
    seed = run["seeds"][str(fold)]
    prediction_path = output / f"predictions_NFMIRT_fold{fold}.csv"
    record_path = output / f"fit_fixed_NFMIRT_fold{fold}.json"
    if _completed_fixed_nfmirt_fold(output, assignments, fold, run):
        return

    train = assignments.loc[assignments.fold != fold].copy()
    test = assignments.loc[assignments.fold == fold].copy()
    if (not set(test.user_id).issubset(set(train.user_id))
            or not set(test.item_id).issubset(set(train.item_id))):
        raise ValueError("A held-out person or item has no training responses")
    q = pd.read_csv(output / "data/Q.csv")
    mapping = {int(row.item_id): sorted(set(ast.literal_eval(row.knowledge_code)))
               for row in q.itertuples(index=False)}
    dimensions = STUDIES["ecpe"]["dimensions"]
    persons, items = int(assignments.user_id.max()), int(assignments.item_id.max())
    if (set(mapping) != set(range(1, items + 1))
            or any(not codes or min(codes) < 1 or max(codes) > dimensions for codes in mapping.values())):
        raise ValueError("Invalid ECPE Q mapping")

    def loader(frame):
        knowledge = torch.zeros((len(frame), dimensions))
        for index, item in enumerate(frame.item_id.to_numpy()):
            knowledge[index][np.asarray(mapping[int(item)]) - 1] = 1.0
        dataset = TensorDataset(
            torch.tensor(frame.user_id.to_numpy(), dtype=torch.int64) - 1,
            torch.tensor(frame.item_id.to_numpy(), dtype=torch.int64) - 1,
            knowledge, torch.tensor(frame.score.to_numpy(), dtype=torch.float32),
        )
        return DataLoader(dataset, batch_size=configuration["batch_size"], shuffle=False)

    torch.set_num_threads(configuration["threads"])
    torch.manual_seed(seed)
    model = NFMIRT(dimensions, items, persons)
    optimizer = torch.optim.AdamW(model.parameters(), lr=configuration["learning_rate"],
                                  weight_decay=configuration["weight_decay"])
    loss_function = torch.nn.BCELoss()
    train_loader = loader(train)
    trace = []
    started = time.perf_counter()
    model.train()
    for epoch in range(1, configuration["epochs"] + 1):
        losses = []
        for user, item, knowledge, observed in train_loader:
            loss = loss_function(model(user, item, knowledge), observed)
            loss = loss + configuration["embedding_l2"] * (
                model.a.weight.pow(2).mean() + model.b.weight.pow(2).mean())
            loss = loss + configuration["theta_mean_penalty"] * model.theta_mean(user).pow(2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        trace.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "learning_rate": configuration["learning_rate"]})
        if epoch == 1 or epoch % 10 == 0:
            print(f"NFMIRT fold {fold}: fixed epoch {epoch}/{configuration['epochs']}, "
                  f"training loss={trace[-1]['train_loss']:.8f}", flush=True)
    seconds = time.perf_counter() - started
    model.eval()
    probabilities = []
    with torch.no_grad():
        for user, item, knowledge, _ in loader(test):
            probabilities.extend(model(user, item, knowledge).tolist())
    frame = test[["user_id", "item_id", "score"]].rename(columns={"score": "observed"})
    frame.insert(0, "Fold", fold)
    frame.insert(1, "Method", "NFMIRT")
    frame["probability"] = probabilities
    write_csv(output / f"training_fixed_NFMIRT_fold{fold}.csv", pd.DataFrame(trace), index=False)
    write_csv(prediction_path, frame, index=False)
    _prediction_frame(prediction_path, assignments, fold)
    write_json(record_path, {
        "method": "NFMIRT", "fold": fold, "seed": seed, "configuration": configuration,
        "protocol": run["protocol"], "epochs": configuration["epochs"],
        "train_responses": len(train), "test_responses": len(test), "seconds": seconds,
        "hyperparameter_search": False, "ensemble": False,
        "early_stopping": False, "learning_rate_schedule": False,
        "prediction_sha256": sha256(prediction_path), "software": environment(),
    })


def _prediction_frame(path: Path, assignments: pd.DataFrame, fold: int) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    pairs = assignments.loc[assignments.fold == fold, ["user_id", "item_id", "score"]]
    checked = frame.merge(pairs, on=["user_id", "item_id"], validate="one_to_one")
    if (
        len(frame) != len(pairs)
        or len(checked) != len(pairs)
        or not (checked.observed == checked.score).all()
        or not checked.probability.between(0, 1).all()
        or ("Fold" in frame and not frame.Fold.eq(fold).all())
    ):
        raise ValueError("Predictions do not match the held-out responses")
    return frame


def fit(output: Path, method: str, folds: list[int], rscript: str, vae_python: Path | None):
    if not folds or len(set(folds)) != len(folds) or any(f not in FOLDS for f in folds):
        raise ValueError("Select distinct fold numbers from 1 to 5")
    if method not in METHODS:
        raise ValueError("Unknown estimation method")
    check_run(output)
    output = output.resolve()
    label = "VAE-MIRT" if method == "VAE" else method
    execution_path = output / f"execution_{method}.json"
    previous = json.loads(execution_path.read_text()) if execution_path.exists() else {}
    assignments = pd.read_csv(output / "ecpe_cv_assignments.csv")
    for fold in previous.get("folds", []):
        path = output / f"predictions_{label}_fold{fold}.csv"
        _prediction_frame(path, assignments, fold)
        recorded = previous.get("prediction_checksums", {}).get(str(fold))
        if recorded is not None and sha256(path) != recorded:
            raise ValueError("Completed cross-validation predictions have changed")

    if method == "NFMIRT":
        run = _fixed_nfmirt_run(output, previous)
        for fold in folds:
            _fit_fixed_nfmirt_fold(output, assignments, fold, run)
    else:
        if any((output / f"predictions_{label}_fold{fold}.csv").exists() for fold in folds):
            raise FileExistsError("Selected method/fold estimates already exist")
        script = "mirt" if method in ("EM", "QMCEM") else "jml" if method == "JML" else "vae"
        command = [rscript, "--vanilla", str(ROOT / f"R/cv/strict_cv_{script}.R"),
                   str(output / "data"), str(output)]
        if script == "mirt":
            command.append(method)
        command.append(",".join(map(str, folds)))
        runtime = os.environ.copy()
        runtime["PYTHONDONTWRITEBYTECODE"] = "1"
        if script == "vae":
            if vae_python is None:
                raise ValueError("VAE requires --vae-python")
            runtime["RETICULATE_PYTHON"] = str(vae_python.resolve())
        subprocess.run(command, env=runtime, check=True)
    completed = sorted(set(previous.get("folds", [])) | set(folds))
    checksums = {}
    for fold in completed:
        path = output / f"predictions_{label}_fold{fold}.csv"
        _prediction_frame(path, assignments, fold)
        checksums[str(fold)] = sha256(path)
    record = {
        "method": method, "folds": completed, "prediction_checksums": checksums,
        "software": environment(), "hyperparameters_selected_in_this_run": False,
    }
    if method == "NFMIRT":
        record.update(protocol=run["protocol"], configuration=run["configuration"],
                      seeds={str(fold): run["seeds"][str(fold)] for fold in completed}, ensemble=False)
    write_json(execution_path, record)


def summarize(run: Path, output: Path, methods: list[str], diagnostic: bool):
    check_run(run)
    assignments = pd.read_csv(run / "ecpe_cv_assignments.csv")
    rows = []
    for method in methods:
        label = "VAE-MIRT" if method == "VAE" else method
        if method == "NFMIRT":
            if not (run / "fixed_NFMIRT_run.json").exists():
                raise ValueError("NFMIRT summaries require recorded fixed-configuration fits")
            fixed_run = _fixed_nfmirt_run(run, {})
        for fold in FOLDS:
            path = run / f"predictions_{label}_fold{fold}.csv"
            if not path.exists():
                if diagnostic:
                    continue
                raise FileNotFoundError(path)
            if method == "NFMIRT" and not _completed_fixed_nfmirt_fold(run, assignments, fold, fixed_run):
                raise ValueError("NFMIRT predictions have no matching fixed-configuration fit record")
            frame = _prediction_frame(path, assignments, fold)
            rows.append({
                "Method": method, "Fold": fold, "TestN": len(frame),
                **prediction_metrics(frame.observed.to_numpy(), frame.probability.to_numpy()),
            })
    if not rows:
        raise ValueError("No cross-validation predictions found")
    output = fresh_output(output)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "metrics_by_fold.csv", index=False)
    frame.groupby("Method")[["RMSE", "ACC", "AUC"]].agg(["mean", "std"]).to_csv(
        output / "summary_mean_sd.csv"
    )
    write_json(output / "summary.json", {
        "operation": "ECPE_cross_validation_summary", "folds": len(FOLDS),
        "diagnostic": diagnostic, "method_fold_results": len(frame), "software": environment(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--method", choices=METHODS, default="NFMIRT")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=list(FOLDS))
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--vae-python", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output, args.rscript)
    elif args.action == "fit":
        fit(args.output, args.method, args.folds, args.rscript, args.vae_python)
    else:
        if args.input is None:
            parser.error("summarize requires --input with a cross-validation run directory")
        summarize(args.input, args.output, args.methods, args.diagnostic)
