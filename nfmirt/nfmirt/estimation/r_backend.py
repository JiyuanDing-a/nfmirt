"""Subprocess adapter for the R implementations used as comparison methods."""

import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Mapping, Optional

import pandas as pd

from .data import EstimationData


def run_r_backend(
    method: str,
    data: EstimationData,
    output_dir: Path,
    *,
    seed: int,
    rscript: str,
    reticulate_python: Optional[str],
    options: Mapping,
) -> Dict[str, object]:
    """Run an R estimator and retain its native algorithm and parameterization."""
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = output_dir / "backend_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    response_path = input_dir / "response_matrix.csv"
    q_path = input_dir / "q_matrix.csv"
    pd.DataFrame(data.responses).to_csv(response_path, index=False)
    pd.DataFrame(data.q_matrix).to_csv(q_path, index=False)

    script_directory = Path(__file__).resolve().parent
    script_path = script_directory / "r_run_estimator.R"

    def relative_argument(path: Path) -> str:
        return os.path.relpath(path.resolve(), start=script_directory)

    command = [
        rscript,
        script_path.name,
        "--method",
        method,
        "--responses",
        relative_argument(response_path),
        "--q-matrix",
        relative_argument(q_path),
        "--output",
        relative_argument(output_dir),
        "--seed",
        str(seed),
        "--vae-epochs",
        str(int(options.get("vae_epochs", 50))),
        "--vae-batch-size",
        str(int(options.get("vae_batch_size", 32))),
        "--vae-validation-fraction",
        str(float(options.get("vae_validation_fraction", 0.15))),
    ]
    environment = os.environ.copy()
    if reticulate_python:
        environment["RETICULATE_PYTHON"] = reticulate_python
    completed = subprocess.run(
        command,
        cwd=script_directory,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    (output_dir / "backend_stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    (output_dir / "backend_stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"The {method} R backend failed with exit code {completed.returncode}. "
            f"See {output_dir / 'backend_stderr.log'}."
        )
    summary_frame = pd.read_csv(output_dir / "backend_summary.csv")
    summary = summary_frame.iloc[0].to_dict()
    (output_dir / "backend_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary
