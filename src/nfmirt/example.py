"""Response-only examples, kept separate from fifty-replication study inputs."""

import json
from pathlib import Path

import numpy as np

from .data import PreparedData
from .runtime import ROOT

CONDITION = "NFMIRT500_0_3Mix_non"
FILES = {"y.csv", "train.csv", "Q.csv", "Qmatrix.csv"}


class ExampleData(PreparedData):
    """Read ten execution examples without simulated truths or fitted values."""

    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.root = ROOT
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if (self.manifest.get("operation") != "simulation_example_inputs"
                or self.manifest.get("example_replications") != 10
                or self.manifest.get("formal_replications_per_condition") != 50):
            raise ValueError("Expected the separate ten-replication execution example")
        self.cases = self.manifest["cases"]
        if sorted(c["replicate"] for c in self.cases) != list(range(1, 11)):
            raise ValueError("The example must contain exactly replications 1 to 10")
        expected = {Path("README.md"), Path("manifest.json")}
        for case in self.cases:
            identifier = f"{CONDITION}/{case['replicate']}"
            if (case["condition"] != CONDITION or case["study"] != "study1"
                    or case["case_id"] != identifier or case["directory"] != identifier
                    or (case["n"], case["j"], case["k"]) != (500, 30, 3)
                    or case["seed"] != case["replicate"] or set(case["files"]) != FILES):
                raise ValueError("Unexpected example condition or payload")
            expected.update(Path(identifier) / name for name in FILES)
            y = self.matrix(case, "y.csv")
            q = self.matrix(case, "Qmatrix.csv")
            frame = self.frame(case, "train.csv")
            self.frame(case, "Q.csv")
            if (y.shape != (500, 30) or q.shape != (30, 3)
                    or not np.isin(y, [0, 1]).all() or not np.isin(q, [0, 1]).all()
                    or list(frame.columns) != ["user_id", "item_id", "score"]
                    or len(frame) != 15000 or frame.duplicated(["user_id", "item_id"]).any()
                    or not frame.user_id.isin(range(1, 501)).all()
                    or not frame.item_id.isin(range(1, 31)).all()):
                raise ValueError("Invalid example response or Q-matrix format")
            observed = y[frame.user_id.to_numpy() - 1, frame.item_id.to_numpy() - 1]
            if not np.array_equal(observed, frame.score):
                raise ValueError("Example training rows disagree with responses")
        actual = {p.relative_to(self.directory) for p in self.directory.rglob("*") if p.is_file()}
        if actual != expected:
            raise ValueError("Unexpected or missing example files")

