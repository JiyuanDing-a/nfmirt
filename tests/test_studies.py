"""Check study settings, input formats, and result summaries."""

import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nfmirt.data import PreparedData
from nfmirt.metrics import parameter_metrics, prediction_metrics
from nfmirt.runtime import fresh_output, sha256, write_csv
from nfmirt.simulation import summarize


class StudyTests(unittest.TestCase):
    def test_fixed_design(self):
        settings = json.loads((ROOT / "config/studies.json").read_text())
        self.assertEqual([settings[n]["replications"] for n in ("simulation", "study1", "study2")], [50] * 3)
        states = json.loads((ROOT / "config/condition_states.json").read_text())["conditions"]
        self.assertEqual(sum(c["study"] == "study1" for c in states), 32)
        self.assertEqual(sum(c["study"] == "study2" for c in states), 3)
        self.assertEqual(len({c["condition"] for c in states}), 35)
        self.assertTrue(all(len(c["rng_state"]) == 626 for c in states))

    def test_dependency_records_agree(self):
        import re
        import runpy
        recorded = runpy.run_path(str(ROOT / "tools/check_environment.py"))["VERSIONS"]
        metadata_pins = dict(re.findall(r"([a-zA-Z][a-zA-Z0-9-]*)==([0-9.]+)",
                                       (ROOT / "pyproject.toml").read_text()))
        self.assertEqual(metadata_pins, recorded["training"])
        for backend, filename in (("core", "core"), ("training", "training"), ("vae", "vae")):
            text = (ROOT / f"environment/requirements-{filename}.txt").read_text()
            pins = dict(re.findall(r"^([a-zA-Z][a-zA-Z0-9-]*)==([0-9.]+)$", text, re.MULTILINE))
            if backend == "training":
                pins.update(recorded["core"])
            self.assertEqual(pins, recorded[backend])

    def test_parameter_metrics(self):
        metrics = parameter_metrics(np.array([[0.0], [1.0]]), np.array([[1.0], [2.0]]))
        self.assertEqual(metrics, {"rmse": 1.0, "bias": 1.0})
        with self.assertRaises(ValueError):
            parameter_metrics(np.zeros((1, 1)), np.zeros((2, 1)))
        with self.assertRaises(ValueError):
            parameter_metrics(np.array([[np.nan]]), np.ones((1, 1)))

    def test_probability_metrics(self):
        metrics = prediction_metrics(np.array([0, 1]), np.array([0.1, 0.9]))
        self.assertEqual(metrics["ACC"], 1)
        self.assertEqual(metrics["AUC"], 1)
        self.assertAlmostEqual(metrics["RMSE"], 0.1)

    def test_atomic_csv_keeps_full_precision(self):
        import pandas as pd
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.csv"
            frame = pd.DataFrame({"loss": [0.12345678901234568]})
            write_csv(path, frame, index=False)
            digest = sha256(path)
            with patch.object(frame, "to_csv", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    write_csv(path, frame, index=False)
            self.assertEqual(sha256(path), digest)
            actual = pd.read_csv(path, float_precision="round_trip")
            pd.testing.assert_frame_equal(frame, actual, check_exact=True)

    def test_common_cv_settings(self):
        from nfmirt.settings import CROSS_VALIDATION
        self.assertEqual(CROSS_VALIDATION, {
            "folds": 5,
            "split_seed": 20260813,
            "nfmirt": {
                "epochs": 100,
                "batch_size": 32,
                "learning_rate": 0.005,
                "weight_decay": 0.001,
                "embedding_l2": 0.0005,
                "theta_mean_penalty": 0.005,
                "theta_scale": 4,
                "threads": 1,
            },
        })

    def test_ecpe_raw_integrity(self):
        store = PreparedData(ROOT / "data/ecpe")
        case = store.cases[0]
        self.assertEqual(store.matrix(case, "y.csv").shape, (2922, 28))
        self.assertEqual(store.matrix(case, "Qmatrix.csv").shape, (28, 3))
        self.assertEqual(len(store.frame(case, "train.csv")), 2922 * 28)

    def test_formal_inputs_reject_other_replication_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cases = [{"condition": "synthetic", "replicate": i} for i in range(1, 51)]
            manifest = {"operation": "simulation_inputs", "replications": 50, "cases": cases}
            path = base / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(len(PreparedData(base).cases), 50)
            for count in (10, 30, 49):
                manifest["cases"] = cases[:count]
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    PreparedData(base)
            manifest.update(replications=30, cases=cases[:30])
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                PreparedData(base)

    def test_examples_are_response_only_and_not_formal_inputs(self):
        from nfmirt.example import ExampleData, FILES
        store = ExampleData(ROOT / "data/example")
        self.assertEqual(len(store.cases), 10)
        self.assertTrue(all(set(case["files"]) == FILES for case in store.cases))
        with self.assertRaises(ValueError):
            PreparedData(ROOT / "data/example")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                summarize(ROOT / "data/example", [], Path(directory) / "out", ["JML"])

    def test_source_output_is_protected(self):
        with self.assertRaises(ValueError):
            fresh_output(ROOT / "outputs")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                fresh_output(Path(directory))

    def test_incomplete_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            inputs = base / "inputs"
            inputs.mkdir()
            (inputs / "theta.csv").write_text("x\n0\n1\n2\n")
            (inputs / "diff.csv").write_text("x\n0\n1\n2\n")
            files = {name: {"sha256": sha256(inputs / name)} for name in ("theta.csv", "diff.csv")}
            cases = [{"case_id": f"example/{r}", "directory": ".", "study": "study1", "condition": "example",
                      "replicate": r, "files": files} for r in range(1, 51)]
            (inputs / "manifest.json").write_text(json.dumps({"operation": "simulation_inputs", "replications": 50,
                                                            "cases": cases}))
            fitted = base / "fits/example/1/JML"
            fitted.mkdir(parents=True)
            (fitted / "theta.csv").write_text("x\n0\n1\n2\n")
            (fitted / "intercept.csv").write_text("x\n0\n-1\n-2\n")
            record = {"status": "completed", "case_id": "example/1", "method": "JML", "seconds": 1.0,
                "input_checksums": {name: value["sha256"] for name, value in files.items()},
                "output_checksums": {name: sha256(fitted / name) for name in ("theta.csv", "intercept.csv")}}
            (fitted / "fit.json").write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                summarize(inputs, [base / "fits"], base / "summary", ["JML"])
            summarize(inputs, [base / "fits"], base / "diagnostic", ["JML"], True)
            report = json.loads((base / "diagnostic/summary.json").read_text())
            self.assertFalse(report["complete"])
            self.assertEqual(report["fits"], 1)

    def test_sources_parse(self):
        for folder in ("src", "scripts", "tests", "tools"):
            for path in (ROOT / folder).rglob("*.py"):
                ast.parse(path.read_text(encoding="utf-8"))

    def test_release_has_no_results(self):
        spec = importlib.util.spec_from_file_location("source_check", ROOT / "tools/check_source.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertFalse(module.check()["included_fitted_results"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Training dependencies are optional")
class ModelTests(unittest.TestCase):
    def test_seeded_model_initialization(self):
        import torch
        from nfmirt.model import NFMIRT
        torch.manual_seed(7)
        first = NFMIRT(2, 3, 4)
        torch.manual_seed(7)
        second = NFMIRT(2, 3, 4)
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]))
        prediction = first(torch.tensor([0]), torch.tensor([1]), torch.ones((1, 2)))
        self.assertEqual(tuple(prediction.shape), (1,))
        self.assertTrue(bool(((prediction > 0) & (prediction < 1)).all()))


if __name__ == "__main__":
    unittest.main()
