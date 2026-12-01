"""Generate and fit the five-fold ECPE response-level analysis."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .data import PreparedData
from .metrics import prediction_metrics
from .runtime import METHODS, ROOT, environment, fresh_output, sha256, write_csv, write_json
from .settings import CROSS_VALIDATION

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


def _architecture_directory(output: Path) -> Path:
    """Reuse a stage directory only when it has the same held-out responses."""
    stage = output / "architecture_selection"
    stage.mkdir(exist_ok=True)
    assignments = stage / "ecpe_cv_assignments.csv"
    original = output / assignments.name
    if assignments.exists():
        if sha256(assignments) != sha256(original):
            raise ValueError("Architecture-selection fold assignments have changed")
    elif any(stage.iterdir()):
        raise ValueError("Cannot reuse architecture results without fold assignments")
    else:
        shutil.copyfile(original, assignments)
    return stage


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
        stage_one = _architecture_directory(output)
        pending = []
        for fold in folds:
            destination = output / f"predictions_NFMIRT_fold{fold}.csv"
            if not destination.exists():
                pending.append(fold)
                continue
            existing = _prediction_frame(destination, assignments, fold)
            ensemble = _prediction_frame(
                output / f"predictions_regularized_ensemble_NFMIRT_fold{fold}.csv",
                assignments, fold,
            )
            ensemble["Method"] = "NFMIRT"
            if not existing.equals(ensemble):
                raise ValueError("Completed NFMIRT predictions differ from the ensemble")
        if pending:
            fold_argument = ",".join(map(str, pending))
            stages = (("tune_architecture.py", stage_one), ("tune_regularization.py", output))
            for script, destination in stages:
                subprocess.run(
                    [sys.executable, "-B", str(ROOT / "scripts/ecpe" / script),
                     "--data-dir", str(output / "data"), "--output-dir", str(destination),
                     "--folds", fold_argument],
                    check=True,
                )
            for fold in pending:
                path = output / f"predictions_regularized_ensemble_NFMIRT_fold{fold}.csv"
                frame = _prediction_frame(path, assignments, fold)
                frame["Method"] = "NFMIRT"
                write_csv(output / f"predictions_NFMIRT_fold{fold}.csv", frame, index=False)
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
    write_json(execution_path, {
        "method": method, "folds": completed, "prediction_checksums": checksums,
        "software": environment(), "hyperparameters_selected_in_this_run": method == "NFMIRT",
    })


def summarize(run: Path, output: Path, methods: list[str], diagnostic: bool):
    check_run(run)
    assignments = pd.read_csv(run / "ecpe_cv_assignments.csv")
    rows = []
    for method in methods:
        label = "VAE-MIRT" if method == "VAE" else method
        for fold in FOLDS:
            path = run / f"predictions_{label}_fold{fold}.csv"
            if not path.exists():
                if diagnostic:
                    continue
                raise FileNotFoundError(path)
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
