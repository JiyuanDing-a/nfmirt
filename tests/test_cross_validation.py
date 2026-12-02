"""Check fixed-configuration ECPE fitting, held-out predictions, and continuation."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nfmirt import cross_validation as cv
from nfmirt.runtime import sha256, write_json

HAS_TORCH = importlib.util.find_spec("torch") is not None


class CrossValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"
        (self.output / "data").mkdir(parents=True)
        self.assignments = pd.DataFrame([
            {"user_id": user, "item_id": item, "score": (user + 2 * item + user // 3) % 2,
             "fold": (item + user) % 5 + 1}
            for user in range(1, 11) for item in range(1, 11)
        ])
        self.assignments.to_csv(self.output / "ecpe_cv_assignments.csv", index=False)
        self.assignments[["user_id", "item_id", "score"]].to_csv(
            self.output / "data/train.csv", index=False)
        pd.DataFrame({"item_id": range(1, 11),
                      "knowledge_code": [str([item % 3 + 1]) for item in range(10)]}).to_csv(
            self.output / "data/Q.csv", index=False)
        write_json(self.output / "run.json", {
            "operation": "ECPE_five_fold_analysis", "folds": 5,
            "assignment_sha256": sha256(self.output / "ecpe_cv_assignments.csv"),
            "inputs": {name: sha256(self.output / "data" / name) for name in ("train.csv", "Q.csv")},
        })

    def fit(self, folds):
        if not HAS_TORCH:
            self.skipTest("Training dependencies are optional")
        original_run = cv.subprocess.run

        def checked_run(command, *args, **kwargs):
            if any(str(part).endswith(".py") for part in command):
                raise AssertionError("NFMIRT CV must fit its fixed model directly")
            return original_run(command, *args, **kwargs)

        with patch.object(cv.subprocess, "run", side_effect=checked_run):
            cv.fit(self.output, "NFMIRT", folds, "Rscript", None)

    def record(self, name):
        return json.loads((self.output / name).read_text())

    def prediction(self, fold=1):
        return self.output / f"predictions_NFMIRT_fold{fold}.csv"

    def test_fixed_epochs_and_constant_learning_rate(self):
        self.fit([1])
        trace = pd.read_csv(self.output / "training_fixed_NFMIRT_fold1.csv")
        self.assertEqual(trace.epoch.tolist(), list(range(1, 101)))
        self.assertEqual(trace.learning_rate.unique().tolist(), [0.005])
        record = self.record("fit_fixed_NFMIRT_fold1.json")
        self.assertEqual(record["configuration"], cv.CROSS_VALIDATION["nfmirt"])
        self.assertEqual(record["epochs"], 100)
        self.assertEqual(record["train_responses"], 80)
        self.assertEqual(record["test_responses"], 20)
        for key in ("hyperparameter_search", "ensemble", "early_stopping", "learning_rate_schedule"):
            self.assertIs(record[key], False)
        self.assertIs(self.record("execution_NFMIRT.json")["hyperparameters_selected_in_this_run"], False)

    def test_random_seeds_are_unique_persisted_and_reused(self):
        with patch.object(cv.secrets, "randbits", side_effect=[11, 11, 22, 33, 44, 55]) as random:
            record = cv._fixed_nfmirt_run(self.output, {})
        self.assertEqual(random.call_count, 6)
        self.assertEqual(record["seeds"], {str(fold): 11 * fold for fold in range(1, 6)})
        self.assertEqual(record, self.record("fixed_NFMIRT_run.json"))
        with patch.object(cv.secrets, "randbits", side_effect=AssertionError("Use recorded seeds")):
            self.assertEqual(cv._fixed_nfmirt_run(self.output, {}), record)

    def test_invalid_recorded_seeds_are_rejected(self):
        record = cv._fixed_nfmirt_run(self.output, {})
        for value in (-1, 2**32, 1.5, True, record["seeds"]["2"]):
            changed = {**record, "seeds": {**record["seeds"], "1": value}}
            write_json(self.output / "fixed_NFMIRT_run.json", changed)
            with self.subTest(seed=value), self.assertRaisesRegex(ValueError, "fold seeds"):
                cv._fixed_nfmirt_run(self.output, {})

    def test_separate_fold_calls_preserve_completed_predictions(self):
        self.fit([1])
        path = self.prediction()
        previous = (sha256(path), path.stat().st_mtime_ns)
        seeds = self.record("fixed_NFMIRT_run.json")["seeds"]
        self.fit([1, 2])
        self.assertEqual((sha256(path), path.stat().st_mtime_ns), previous)
        self.assertEqual(self.record("fixed_NFMIRT_run.json")["seeds"], seeds)
        self.assertEqual(self.record("execution_NFMIRT.json")["folds"], [1, 2])

    def test_resume_after_execution_record_interruption(self):
        original_write = cv.write_json

        def interrupted_write(path, record):
            if path.name == "execution_NFMIRT.json":
                raise OSError("Interrupted execution record")
            return original_write(path, record)

        with patch.object(cv, "write_json", side_effect=interrupted_write):
            with self.assertRaises(OSError):
                self.fit([1])
        before = (sha256(self.prediction()), self.prediction().stat().st_mtime_ns)
        self.fit([1])
        self.assertEqual((sha256(self.prediction()), self.prediction().stat().st_mtime_ns), before)
        self.assertEqual(self.record("execution_NFMIRT.json")["folds"], [1])

    def test_interrupted_fold_restarts_with_the_same_seed(self):
        original_write = cv.write_json

        def interrupted_write(path, record):
            if path.name == "fit_fixed_NFMIRT_fold1.json":
                raise OSError("Interrupted fold record")
            return original_write(path, record)

        with patch.object(cv, "write_json", side_effect=interrupted_write):
            with self.assertRaises(OSError):
                self.fit([1])
        before = sha256(self.prediction())
        seeds = self.record("fixed_NFMIRT_run.json")["seeds"]
        self.fit([1])
        self.assertEqual(sha256(self.prediction()), before)
        self.assertEqual(self.record("fixed_NFMIRT_run.json")["seeds"], seeds)

    def test_all_folds_cover_each_response_once_and_summarize(self):
        self.fit(list(cv.FOLDS))
        combined = pd.concat([pd.read_csv(self.prediction(fold)) for fold in cv.FOLDS])
        self.assertEqual(len(combined), len(self.assignments))
        self.assertFalse(combined.duplicated(["user_id", "item_id"]).any())
        target = self.assignments.rename(columns={"score": "observed", "fold": "Fold"})
        checked = combined.merge(target, on=["user_id", "item_id", "Fold", "observed"], validate="one_to_one")
        self.assertEqual(len(checked), len(combined))
        self.assertTrue(combined.probability.between(0, 1).all())
        destination = Path(self.temporary.name) / "summary"
        cv.summarize(self.output, destination, ["NFMIRT"], diagnostic=False)
        self.assertEqual(len(pd.read_csv(destination / "metrics_by_fold.csv")), 5)

    def test_partial_summary_requires_diagnostic_mode(self):
        self.fit([1])
        destination = Path(self.temporary.name) / "summary"
        with self.assertRaises(FileNotFoundError):
            cv.summarize(self.output, destination, ["NFMIRT"], diagnostic=False)
        cv.summarize(self.output, destination, ["NFMIRT"], diagnostic=True)
        self.assertEqual(len(pd.read_csv(destination / "metrics_by_fold.csv")), 1)

    def test_changed_predictions_are_rejected(self):
        self.fit([1])
        frame = pd.read_csv(self.prediction())
        frame.loc[0, "probability"] = 0.123
        frame.to_csv(self.prediction(), index=False)
        with self.assertRaisesRegex(ValueError, "predictions have changed"):
            self.fit([2])
        with self.assertRaisesRegex(ValueError, "fit changed"):
            cv.summarize(self.output, Path(self.temporary.name) / "summary", ["NFMIRT"], True)

    def test_changed_assignments_and_inputs_are_rejected(self):
        assignment = self.output / "ecpe_cv_assignments.csv"
        original = assignment.read_bytes()
        assignment.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "assignments have changed"):
            cv.check_run(self.output)
        assignment.write_bytes(original)
        with (self.output / "data/Q.csv").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "inputs have changed"):
            cv.check_run(self.output)

    def test_changed_configuration_is_rejected_on_resume(self):
        cv._fixed_nfmirt_run(self.output, {})
        changed = {**cv.CROSS_VALIDATION, "nfmirt": {**cv.CROSS_VALIDATION["nfmirt"], "batch_size": 64}}
        with patch.object(cv, "CROSS_VALIDATION", changed):
            with self.assertRaisesRegex(ValueError, "settings or inputs changed"):
                cv._fixed_nfmirt_run(self.output, {})

    def test_changed_source_record_is_rejected(self):
        record = cv._fixed_nfmirt_run(self.output, {})
        record["source_checksums"]["model.py"] = "changed"
        write_json(self.output / "fixed_NFMIRT_run.json", record)
        with self.assertRaisesRegex(ValueError, "settings or inputs changed"):
            cv._fixed_nfmirt_run(self.output, {})

    def test_unidentified_execution_is_rejected(self):
        previous = {"folds": [], "hyperparameters_selected_in_this_run": True}
        with self.assertRaisesRegex(ValueError, "another protocol"):
            cv._fixed_nfmirt_run(self.output, previous)

    def test_summary_requires_fixed_configuration_provenance(self):
        with self.assertRaisesRegex(ValueError, "recorded fixed-configuration fits"):
            cv.summarize(self.output, Path(self.temporary.name) / "summary", ["NFMIRT"], True)
        cv._fixed_nfmirt_run(self.output, {})
        frame = self.assignments.loc[self.assignments.fold == 1, ["user_id", "item_id", "score"]]
        frame.rename(columns={"score": "observed"}).assign(probability=0.5).to_csv(
            self.prediction(), index=False)
        with self.assertRaisesRegex(ValueError, "no matching fixed-configuration fit"):
            cv.summarize(self.output, Path(self.temporary.name) / "summary", ["NFMIRT"], True)

    def test_completed_fit_protocol_cannot_change(self):
        self.fit([1])
        record = self.record("fit_fixed_NFMIRT_fold1.json")
        record["protocol"] = "unidentified"
        write_json(self.output / "fit_fixed_NFMIRT_fold1.json", record)
        with self.assertRaisesRegex(ValueError, "fit changed"):
            self.fit([1])

    @unittest.skipUnless(HAS_TORCH, "Training dependencies are optional")
    def test_held_out_labels_cannot_change_fitted_predictions(self):
        record = cv._fixed_nfmirt_run(self.output, {})
        other = Path(self.temporary.name) / "other"
        shutil.copytree(self.output, other)
        altered = self.assignments.copy()
        held_out = altered.fold == 1
        altered.loc[held_out, "score"] = 1 - altered.loc[held_out, "score"]
        cv._fit_fixed_nfmirt_fold(self.output, self.assignments, 1, record)
        cv._fit_fixed_nfmirt_fold(other, altered, 1, record)
        first = pd.read_csv(self.prediction(), float_precision="round_trip")
        second = pd.read_csv(other / self.prediction().name, float_precision="round_trip")
        np.testing.assert_array_equal(first.probability, second.probability)
        self.assertTrue((first.observed == 1 - second.observed).all())

    def test_comparison_method_keeps_its_r_entry_point(self):
        def estimator(command, **kwargs):
            self.assertEqual(Path(command[2]).name, "strict_cv_jml.R")
            self.assertEqual(command[-1], "1,2")
            for fold in (1, 2):
                frame = self.assignments.loc[self.assignments.fold == fold, ["user_id", "item_id", "score"]]
                frame.rename(columns={"score": "observed"}).assign(probability=0.5).to_csv(
                    self.output / f"predictions_JML_fold{fold}.csv", index=False)

        with patch.object(cv.subprocess, "run", side_effect=estimator), patch.object(cv, "environment", return_value={}):
            cv.fit(self.output, "JML", [1, 2], "Rscript", None)
        self.assertEqual(self.record("execution_JML.json")["folds"], [1, 2])

    def test_invalid_fold_and_method_selection_is_rejected(self):
        for folds in ([], [0], [6], [1, 1]):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                cv.fit(self.output, "NFMIRT", folds, "Rscript", None)
        with self.assertRaisesRegex(ValueError, "Unknown estimation method"):
            cv.fit(self.output, "other", [1], "Rscript", None)


if __name__ == "__main__":
    unittest.main()
