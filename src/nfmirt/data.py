"""Checksum-verified access to generated study inputs and raw ECPE data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .runtime import ROOT, sha256


class PreparedData:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.root = ROOT
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("dataset") == "ECPE":
            self.cases = [self.manifest]
        elif self.manifest.get("operation") == "simulation_inputs" and self.manifest.get("replications") == 50:
            self.cases = self.manifest["cases"]
            if not self.cases or any(c["replicate"] not in range(1, 51) for c in self.cases):
                raise ValueError("Invalid fixed fifty-replication study inputs")
            for condition in {c["condition"] for c in self.cases}:
                repetitions = [c["replicate"] for c in self.cases if c["condition"] == condition]
                if sorted(repetitions) != list(range(1, 51)):
                    raise ValueError("Each prepared condition must contain exactly fifty datasets")
        else:
            raise ValueError("Expected generated simulation inputs or raw ECPE inputs")

    def frame(self, case: dict, name: str) -> pd.DataFrame:
        path = (self.directory / case["directory"] / name).resolve()
        if self.directory not in path.parents or name not in case["files"]:
            raise ValueError("Invalid input path")
        if sha256(path) != case["files"][name]["sha256"]:
            raise ValueError(f"Input checksum mismatch: {case['case_id']}:{name}")
        return pd.read_csv(path, float_precision="round_trip")

    def matrix(self, case: dict, name: str) -> np.ndarray:
        return self.frame(case, name).to_numpy(dtype=np.float64)
