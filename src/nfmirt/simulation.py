"""NFMIRT estimation and RMSE/Bias summaries for the fixed simulation design."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import PreparedData
from .metrics import parameter_metrics
from .runtime import METHODS, fresh_output, sha256, write_json


def fit(inputs: Path, output: Path, replicate=None, condition=None, resume=False):
    from .training import train_selected

    store = PreparedData(inputs)
    cases = [c for c in store.cases if (replicate is None or c["replicate"] == replicate)
             and (condition is None or c["condition"] == condition)]
    if not cases:
        raise ValueError("No cases selected")
    marker = {"operation": "study_estimation", "input_sha256": sha256(inputs / "manifest.json"),
              "cases": [c["case_id"] for c in cases]}
    if resume:
        output = output.resolve()
        if json.loads((output / "run.json").read_text()) != marker:
            raise ValueError("Resume requires the identical case selection and inputs")
    else:
        output = fresh_output(output)
        write_json(output / "run.json", marker)
    return train_selected(store, cases, output, resume)


def summarize(inputs: Path, results: list[Path], output: Path, methods: list[str], diagnostic=False):
    store = PreparedData(inputs)
    if store.manifest.get("operation") != "simulation_inputs":
        raise ValueError("Simulation summaries require simulated truths")
    rows, seen = [], set()
    for case in store.cases:
        expected_inputs = {name: meta["sha256"] for name, meta in case["files"].items()}
        for result in results:
            for method in methods:
                folder = result / case["condition"] / str(case["replicate"]) / method
                if not (folder / "fit.json").exists():
                    continue
                key = (case["case_id"], method)
                if key in seen:
                    raise ValueError("Duplicate method estimates supplied")
                seen.add(key)
                record = json.loads((folder / "fit.json").read_text())
                if (record["status"] != "completed" or record["case_id"] != case["case_id"]
                        or record["method"] != method or record["input_checksums"] != expected_inputs):
                    raise ValueError("Estimate metadata do not match the simulation inputs")
                for name in ("theta.csv", "intercept.csv"):
                    if sha256(folder / name) != record["output_checksums"][name]:
                        raise ValueError("An estimated parameter file has changed")
                theta = pd.read_csv(folder / "theta.csv", float_precision="round_trip").to_numpy()
                metrics = parameter_metrics(store.matrix(case, "theta.csv"), theta)
                row = {"study": case["study"], "condition": case["condition"], "replicate": case["replicate"],
                       "method": method, "converged": record.get("converged"), "seconds": record["seconds"],
                       **{"theta_" + name: value for name, value in metrics.items()}}
                if case["study"] == "study1":
                    intercept = pd.read_csv(folder / "intercept.csv", float_precision="round_trip").to_numpy()
                    metrics = parameter_metrics(-store.matrix(case, "diff.csv"), intercept)
                    row.update({"d_" + name: value for name, value in metrics.items()})
                rows.append(row)
    if not rows:
        raise ValueError("No fresh estimates found")
    frame = pd.DataFrame(rows)
    groups = pd.MultiIndex.from_product([sorted({c["condition"] for c in store.cases}), methods],
                                        names=["condition", "method"])
    counts = frame.groupby(["condition", "method"]).replicate.nunique().reindex(groups, fill_value=0)
    complete = bool(counts.eq(50).all())
    if not complete and not diagnostic:
        raise ValueError("A final summary requires fifty fits per condition and requested method")
    output = fresh_output(output)
    frame.to_csv(output / "replication_metrics.csv", index=False)
    columns = [name for name in frame if name.endswith(("_rmse", "_bias"))] + ["seconds"]
    grouped = frame.groupby(["study", "condition", "method"])
    grouped[columns].mean().join(grouped.size().rename("replications")).to_csv(output / "condition_means.csv")
    grouped[columns].std(ddof=1).to_csv(output / "condition_standard_deviations.csv")
    counts.rename("replications").to_csv(output / "completion_counts.csv")
    write_json(output / "summary.json", {"operation": "simulation_summary", "replications": 50,
        "complete": complete, "diagnostic": diagnostic, "fits": len(frame), "methods": methods,
        "nonconverged_fits": int(frame.converged.eq(False).sum())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--replicate", type=int, choices=range(1, 51))
    training.add_argument("--condition")
    training.add_argument("--resume", action="store_true")
    summary = commands.add_parser("summarize")
    summary.add_argument("--results", type=Path, nargs="+", required=True)
    summary.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    summary.add_argument("--diagnostic", action="store_true")
    for command in (training, summary):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.input, args.output, args.replicate, args.condition, args.resume)
    else:
        summarize(args.input, args.results, args.output, args.methods, args.diagnostic)
