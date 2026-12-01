"""CPU training and parameter exports for study inputs."""

from __future__ import annotations

import ast
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .model import NFMIRT
from .runtime import environment, sha256, write_json
from .data import PreparedData


def loaders(store: PreparedData, case: dict, batch_size: int) -> tuple[DataLoader, DataLoader]:
    """Load response batches in the supplied row order with Q.csv dimension codes."""
    frame = store.frame(case, "train.csv")
    q = store.frame(case, "Q.csv")
    if list(frame.columns) != ["user_id", "item_id", "score"]:
        raise ValueError("Unexpected training columns.")
    if len(frame) != case["n"] * case["j"] or frame.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Training data must contain every person-item pair exactly once.")
    if not frame.score.isin([0, 1]).all():
        raise ValueError("Only the prepared binary, complete-response data are supported.")
    mapping = {}
    for row in q.itertuples(index=False):
        codes = sorted(set(ast.literal_eval(row.knowledge_code)))
        if not codes or min(codes) < 1 or max(codes) > case["k"]:
            raise ValueError("Invalid Q.csv knowledge codes.")
        mapping[int(row.item_id)] = codes
    if set(mapping) != set(range(1, case["j"] + 1)):
        raise ValueError("Q.csv item IDs are incomplete or duplicated.")
    user = frame.user_id.to_numpy(dtype=np.int64)
    item = frame.item_id.to_numpy(dtype=np.int64)
    if user.min() != 1 or user.max() != case["n"] or item.min() != 1 or item.max() != case["j"]:
        raise ValueError("Person/item identifiers do not match the manifest.")
    knowledge = torch.zeros((len(frame), case["k"]))
    for index, item_id in enumerate(item):
        knowledge[index][np.asarray(mapping[item_id]) - 1] = 1.0
    dataset = TensorDataset(torch.tensor(user, dtype=torch.int64) - 1,
                            torch.tensor(item, dtype=torch.int64) - 1,
                            knowledge, torch.tensor(frame.score.to_numpy(), dtype=torch.float32))
    # Both loaders use the full response table in the supplied row order.
    return (DataLoader(dataset, batch_size=batch_size, shuffle=False),
            DataLoader(dataset, batch_size=batch_size, shuffle=False))


def layer_frame(state: dict) -> pd.DataFrame:
    rows = []
    for layer in ("prednet_full3", "prednet_full33", "prednet_full333"):
        for field in ("weight", "bias"):
            values = state[f"{layer}.{field}"].numpy()
            if field == "weight":
                values = np.abs(values)
            flat = values.ravel()
            percentiles = np.percentile(flat, [25, 50, 75])
            statistics = dict(min=flat.min(), max=flat.max(), mean=flat.mean(), std=flat.std(),
                              p25=percentiles[0], p50=percentiles[1], p75=percentiles[2],
                              shape=str(values.shape))
            for index, value in enumerate(flat):
                rows.append({"layer": f"{layer}_{field}", "element_index": index,
                             "value": value, **statistics})
    return pd.DataFrame(rows)


def train_case(store: PreparedData, case: dict, output: Path, configuration: dict) -> dict:
    """Train once and save the study parameter exports."""
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(configuration["threads"])
    torch.manual_seed(case["seed"])
    train, validation = loaders(store, case, configuration["batch_size"])
    model = NFMIRT(case["k"], case["j"], case["n"])
    model.train()
    loss_function = torch.nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=case["learning_rate"],
                                  weight_decay=configuration["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=configuration["scheduler_factor"],
        patience=configuration["scheduler_patience"], min_lr=configuration["scheduler_min_lr"]
    )
    best_loss, best_epoch, stale = np.inf, 1, 0
    best_state, trace = None, []
    started = time.perf_counter()
    for epoch in range(1, configuration["max_epochs"] + 1):
        losses = []
        for user, item, knowledge, response in train:
            prediction = model(user, item, knowledge)
            bce = loss_function(prediction, response)
            l2 = configuration["embedding_l2"] * (
                model.a.weight.pow(2).mean() + model.b.weight.pow(2).mean()
            )
            mean_penalty = configuration["theta_mean_penalty"] * model.theta_mean(user).pow(2)
            total = bce + l2 + mean_penalty
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            losses.append(total.mean().item())
        validation_losses = []
        with torch.no_grad():
            for user, item, knowledge, response in validation:
                loss = loss_function(model(user, item, knowledge), response)
                validation_losses.append(loss.mean().item())
        validation_loss = np.mean(validation_losses)
        scheduler.step(validation_loss)
        trace.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "validation_loss": float(validation_loss),
                      "learning_rate": optimizer.param_groups[0]["lr"]})
        if best_loss - validation_loss >= configuration["epsilon"]:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"{case['case_id']}: epoch {epoch}, validation BCE={validation_loss:.8f}",
                  flush=True)
        if stale == configuration["patience"]:
            break
    elapsed = time.perf_counter() - started
    if best_state is None:
        raise ValueError("Training did not produce a finite best state.")
    theta = (torch.tanh(best_state["a.weight"]) * 4).numpy().astype(np.float64)
    difficulty = (torch.tanh(best_state["b.weight"]) * 4).numpy().astype(np.float64)
    exported_layers = layer_frame(best_state)
    exported_layers.to_csv(output / "network_parameters.csv", index=False)
    pd.DataFrame(trace).to_csv(output / "training_trace.csv", index=False)
    pd.DataFrame({"seconds": [elapsed]}).to_csv(output / "runtime.csv", index=False)
    torch.save(best_state, output / "model.pt")
    pd.DataFrame(-difficulty).to_csv(output / "intercept.csv", index=False)
    # Export parameter tables without CSV row indices.
    pd.DataFrame(theta).to_csv(output / "theta.csv", index=False)
    pd.DataFrame(difficulty).to_csv(output / "difficulty.csv", index=False)
    report = {"status": "completed", "case_id": case["case_id"], "method": "NFMIRT",
              "seed": case["seed"], "learning_rate": case["learning_rate"],
              "best_epoch": best_epoch, "stopped_epoch": len(trace), "seconds": elapsed,
              "configuration": configuration, "software": environment(),
              "input_checksums": {name: meta["sha256"] for name, meta in case["files"].items()},
              "output_checksums": {name: sha256(output / name) for name in (
                  "theta.csv", "intercept.csv", "difficulty.csv", "network_parameters.csv", "model.pt")}}
    write_json(output / "fit.json", report)
    return report


def train_selected(store: PreparedData, cases: list[dict], output: Path, resume: bool = False) -> dict:
    configuration = json.loads((store.root / "config/studies.json").read_text())["training"]
    fingerprint = hashlib.sha256(json.dumps({
        "configuration": configuration,
        "sources": {name: sha256(Path(__file__).parent / name) for name in ("model.py", "training.py")},
    }, sort_keys=True).encode()).hexdigest()
    summaries = []
    for case in cases:
        folder = output / case["condition"] / str(case["replicate"]) / "NFMIRT"
        record = folder / "fit.json"
        if resume and record.exists():
            previous = json.loads(record.read_text(encoding="utf-8"))
            expected = {name: meta["sha256"] for name, meta in case["files"].items()}
            required = {"theta.csv", "intercept.csv", "difficulty.csv", "network_parameters.csv", "model.pt"}
            valid = (previous.get("status") == "completed" and previous.get("engine_fingerprint") == fingerprint
                     and previous.get("input_checksums") == expected
                     and set(previous.get("output_checksums", {})) == required
                     and all(sha256(folder / name) == digest
                             for name, digest in previous["output_checksums"].items()))
            if not valid:
                raise ValueError(f"Unsafe resume: {case['case_id']}")
            summaries.append(previous)
            continue
        report = train_case(store, case, folder, configuration)
        report["engine_fingerprint"] = fingerprint
        write_json(record, report)
        summaries.append(report)
    report = {"status": "completed", "method": "NFMIRT", "cases": len(summaries),
              "engine_fingerprint": fingerprint,
              "results": [{"case_id": r["case_id"], "best_epoch": r["best_epoch"]} for r in summaries]}
    write_json(output / "training_summary.json", report)
    return report
