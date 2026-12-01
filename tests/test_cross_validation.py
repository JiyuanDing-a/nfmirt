"""Exercise fold continuation with synthetic responses and isolated outputs."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nfmirt import cross_validation as cv
from nfmirt.runtime import sha256, write_json


class CrossValidationTests(unittest.TestCase):
    def setUp(self):
        environment = patch.object(cv, "environment", return_value={})
        environment.start()
        self.addCleanup(environment.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"
        (self.output / "data").mkdir(parents=True)
        self.assignments = pd.DataFrame([
            {"user_id": user, "item_id": fold, "score": user - 1, "fold": fold}
            for fold in cv.FOLDS for user in (1, 2)
        ])
        self.assignments.to_csv(self.output / "ecpe_cv_assignments.csv", index=False)
        self.assignments.to_csv(self.output / "data/train.csv", index=False)
        write_json(self.output / "run.json", {
            "operation": "ECPE_five_fold_analysis", "folds": 5,
            "assignment_sha256": sha256(self.output / "ecpe_cv_assignments.csv"),
            "inputs": {"train.csv": sha256(self.output / "data/train.csv")},
        })

    def fake_estimator(self, command, **kwargs):
        if "--folds" in command:
            if Path(command[2]).name == "tune_architecture.py":
                return
            folds = command[command.index("--folds") + 1]
            label = "regularized_ensemble_NFMIRT"
        else:
            folds = command[-1]
            label = "EM" if "EM" in command else "JML"
        for fold in map(int, folds.split(",")):
            frame = self.assignments.loc[self.assignments.fold == fold].copy()
            frame = frame.rename(columns={"score": "observed", "fold": "Fold"})
            frame["Method"] = label
            frame["probability"] = [0.12345678901234568, 0.8765432109876543]
            frame.to_csv(self.output / f"predictions_{label}_fold{fold}.csv", index=False)

    def fit(self, folds, method="NFMIRT"):
        cv.fit(self.output, method, folds, "Rscript", None)

    def record(self, method="NFMIRT"):
        return json.loads((self.output / f"execution_{method}.json").read_text())

    @patch.object(cv.subprocess, "run")
    def test_separate_fold_calls_preserve_completed_predictions(self, run):
        run.side_effect = self.fake_estimator
        self.fit([1])
        path = self.output / "predictions_NFMIRT_fold1.csv"
        digest, modified = sha256(path), path.stat().st_mtime_ns
        self.fit([1, 2])
        self.assertEqual(run.call_count, 4)
        self.assertEqual(run.call_args.args[0][-1], "2")
        self.assertEqual((sha256(path), path.stat().st_mtime_ns), (digest, modified))
        self.assertEqual(self.record()["folds"], [1, 2])
        self.assertEqual(set(self.record()["prediction_checksums"]), {"1", "2"})
        run.reset_mock()
        self.fit([1, 2])
        run.assert_not_called()

    @patch.object(cv.subprocess, "run")
    def test_interrupted_second_stage_can_continue(self, run):
        calls = 0

        def interrupted(command, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise subprocess.CalledProcessError(1, command)
            return self.fake_estimator(command, **kwargs)

        run.side_effect = interrupted
        with self.assertRaises(subprocess.CalledProcessError):
            self.fit([1])
        self.assertFalse((self.output / "execution_NFMIRT.json").exists())
        run.side_effect = self.fake_estimator
        self.fit([1])
        self.assertEqual(self.record()["folds"], [1])

    @patch.object(cv.subprocess, "run")
    def test_existing_ensemble_can_be_exported_after_interruption(self, run):
        self.fake_estimator(["python", "-B", "tune_regularization.py", "--folds", "1"])
        run.side_effect = self.fake_estimator
        self.fit([1])
        expected = pd.read_csv(
            self.output / "predictions_regularized_ensemble_NFMIRT_fold1.csv",
            float_precision="round_trip",
        )
        actual = pd.read_csv(
            self.output / "predictions_NFMIRT_fold1.csv", float_precision="round_trip"
        )
        pd.testing.assert_series_equal(actual.probability, expected.probability)

    @patch.object(cv.subprocess, "run")
    def test_changed_stage_assignments_are_rejected(self, run):
        stage = cv._architecture_directory(self.output)
        (stage / "ecpe_cv_assignments.csv").write_text("invalid\n")
        with self.assertRaisesRegex(ValueError, "assignments have changed"):
            self.fit([1])
        run.assert_not_called()

    @patch.object(cv.subprocess, "run")
    def test_unidentified_stage_cache_is_rejected(self, run):
        stage = self.output / "architecture_selection"
        stage.mkdir()
        (stage / "candidate.csv").write_text("unknown\n")
        with self.assertRaisesRegex(ValueError, "without fold assignments"):
            self.fit([1])
        run.assert_not_called()

    @patch.object(cv.subprocess, "run")
    def test_changed_raw_inputs_are_rejected(self, run):
        (self.output / "data/train.csv").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "inputs have changed"):
            self.fit([1])
        run.assert_not_called()

    @patch.object(cv.subprocess, "run")
    def test_changed_completed_prediction_is_rejected(self, run):
        run.side_effect = self.fake_estimator
        self.fit([1])
        path = self.output / "predictions_NFMIRT_fold1.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "probability"] = 0.3
        frame.to_csv(path, index=False)
        run.reset_mock()
        with self.assertRaisesRegex(ValueError, "predictions have changed"):
            self.fit([2])
        run.assert_not_called()

    @patch.object(cv.subprocess, "run")
    def test_comparison_records_are_merged_without_overwriting(self, run):
        run.side_effect = self.fake_estimator
        self.fit([1], "EM")
        self.fit([2], "EM")
        self.assertEqual(self.record("EM")["folds"], [1, 2])
        with self.assertRaises(FileExistsError):
            self.fit([1], "EM")

    def test_fold_selection_is_validated(self):
        for folds in ([], [0], [6], [1, 1]):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                self.fit(folds)

    @patch.object(cv.subprocess, "run")
    def test_predictions_must_match_held_out_responses(self, run):
        def mismatched(command, **kwargs):
            self.fake_estimator(command, **kwargs)
            if Path(command[2]).name == "tune_regularization.py":
                path = self.output / "predictions_regularized_ensemble_NFMIRT_fold1.csv"
                frame = pd.read_csv(path)
                frame.loc[0, "observed"] = 1
                frame.to_csv(path, index=False)

        run.side_effect = mismatched
        with self.assertRaisesRegex(ValueError, "held-out responses"):
            self.fit([1])
        self.assertFalse((self.output / "predictions_NFMIRT_fold1.csv").exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "Training dependencies are optional")
class TuningCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        self.modules = {}
        for name in ("tune_architecture", "tune_regularization"):
            spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/ecpe/{name}.py")
            module = importlib.util.module_from_spec(spec)
            previous = sys.modules.get(name)
            sys.modules[name] = module
            self.addCleanup(self.restore_module, name, previous)
            spec.loader.exec_module(module)
            self.modules[name] = module

    @staticmethod
    def restore_module(name, previous):
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous

    def test_architecture_requires_complete_parameter_exports(self):
        module = self.modules["tune_architecture"]
        names = [
            "metrics_tuned_NFMIRT_fold1.csv", "predictions_tuned_NFMIRT_fold1.csv",
            "theta_tuned_NFMIRT_fold1.csv", "difficulty_tuned_NFMIRT_fold1.csv",
        ]
        for name in names[:2]:
            (self.output / name).touch()
        with patch.object(module.pd, "read_csv", side_effect=RuntimeError("refit required")):
            with self.assertRaisesRegex(RuntimeError, "refit required"):
                module.run_fold(self.output, self.output, 1)
        for name in names[2:]:
            (self.output / name).touch()
        with patch.object(module.pd, "read_csv") as read:
            module.run_fold(self.output, self.output, 1)
            read.assert_not_called()

    def test_ensemble_requires_all_seed_parameter_exports(self):
        module = self.modules["tune_regularization"]
        names = [
            "metrics_regularized_ensemble_NFMIRT_fold1.csv",
            "predictions_regularized_ensemble_NFMIRT_fold1.csv",
            "seed_metrics_regularized_NFMIRT_fold1.csv",
        ]
        for seed in range(1, 4):
            names.extend([
                f"theta_regularized_NFMIRT_fold1_seed{seed}.csv",
                f"difficulty_regularized_NFMIRT_fold1_seed{seed}.csv",
            ])
        for name in names[:-1]:
            (self.output / name).touch()
        with patch.object(module.pd, "read_csv", side_effect=RuntimeError("refit required")):
            with self.assertRaisesRegex(RuntimeError, "refit required"):
                module.run_fold(self.output, self.output, 1)
        (self.output / names[-1]).touch()
        with patch.object(module.pd, "read_csv") as read:
            module.run_fold(self.output, self.output, 1)
            read.assert_not_called()

    def test_candidate_cache_retains_binary_float_value(self):
        module = self.modules["tune_architecture"]
        candidate = self.output / "candidate_metrics"
        candidate.mkdir()
        loss = 0.12345678901234568
        name = module.config_name(0.001, 32, 4.0)
        pd.DataFrame([{"BestValidationLoss": loss}]).to_csv(
            candidate / f"fold1_{name}.csv", index=False
        )
        cached = module.fit_candidate(
            fold=1, seed=1, inner_train=None, validation=None, mapping=None,
            dimensions=3, n_item=28, n_person=12, device="cpu", output_dir=self.output,
            lr=0.001, batch_size=32, theta_scale=4.0,
        )
        self.assertEqual(cached["BestValidationLoss"], loss)


if __name__ == "__main__":
    unittest.main()
