"""Check that the release contains source, initialization states, and raw inputs only."""

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TEXT = {".py", ".R", ".md", ".txt", ".json", ".csv", ".toml", ".yml", ".yaml", ".cff"}
HAN = re.compile("[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0003134f]")
FORBIDDEN_NAME = "nn" + "fmirt"
RAW = {"y.csv", "train.csv", "Q.csv", "Qmatrix.csv"}


def check():
    checked = 0
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
               or part.startswith(".venv") for part in relative.parts):
            continue
        if path.is_dir():
            if relative.parts[0] in {"outputs", "validation", "reference"}:
                raise ValueError(f"Run artifacts are not permitted in the release: {relative}")
            continue
        if path.suffix.lower() in {".zip", ".pt", ".rds", ".rdata", ".rdatatmp", ".pkl",
                                   ".npy", ".npz", ".h5", ".keras", ".ckpt"}:
            raise ValueError(f"Fitted or generated payload in source project: {relative}")
        if path.suffix == ".csv" and not (relative.parts[0] == "environment"
                or (relative.parts[:2] == ("data", "ecpe") and path.name in RAW)
                or (len(relative.parts) == 5 and relative.parts[:3] ==
                    ("data", "example", "NFMIRT500_0_3Mix_non")
                    and relative.parts[3] in {str(i) for i in range(1, 11)}
                    and path.name in RAW)):
            raise ValueError(f"Unexpected data table: {relative}")
        if path.suffix in TEXT:
            source = path.read_text(encoding="utf-8-sig")
            if HAN.search(source) or HAN.search(str(relative)):
                raise ValueError(f"Release text must be English: {relative}")
            if FORBIDDEN_NAME in source.lower() or FORBIDDEN_NAME in str(relative).lower():
                raise ValueError(f"Use the NFMIRT name consistently: {relative}")
            if path.suffix == ".py":
                ast.parse(source, filename=str(relative))
            checked += 1
    settings = json.loads((ROOT / "config/studies.json").read_text())
    if any(settings[name]["replications"] != 50 for name in ("simulation", "study1", "study2")):
        raise ValueError("Simulation studies must have exactly fifty replications")
    from nfmirt.example import ExampleData
    examples = ExampleData(ROOT / "data/example")
    return {"status": "passed", "text_files_checked": checked,
            "simulation_replications": 50, "example_replications": len(examples.cases),
            "included_simulation_truths": False, "included_fitted_results": False}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
