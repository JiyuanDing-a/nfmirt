"""Public orchestration API for all estimators used in the manuscript."""

import json
import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Union

from .data import load_estimation_data
from .registry import METHOD_SPECS, canonical_method_name


PathLike = Union[str, Path]


def run_estimator(
    method: str,
    response_matrix: PathLike,
    q_matrix: PathLike,
    output_dir: PathLike,
    *,
    seed: int = 2026,
    device: str = "auto",
    rscript: Optional[str] = None,
    reticulate_python: Optional[str] = None,
    options: Optional[Mapping] = None,
) -> Dict[str, object]:
    """Fit one manuscript estimator through a common file and result contract."""
    canonical_method = canonical_method_name(method)
    method_spec = METHOD_SPECS[canonical_method]
    data = load_estimation_data(response_matrix, q_matrix)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    method_options = dict(options or {})

    if method_spec.backend == "python":
        from .nfmirt_backend import run_nfmirt_backend

        backend_summary = run_nfmirt_backend(
            data,
            output_path,
            seed=seed,
            device=device,
            options=method_options,
        )
    else:
        from .r_backend import run_r_backend

        resolved_rscript = rscript or os.environ.get("R_SCRIPT", "Rscript")
        backend_summary = run_r_backend(
            canonical_method,
            data,
            output_path,
            seed=seed,
            rscript=resolved_rscript,
            reticulate_python=reticulate_python,
            options=method_options,
        )

    metadata = {
        "method": canonical_method,
        "backend": method_spec.backend,
        "item_parameter_scale": method_spec.item_parameter_scale,
        "response_matrix": str(Path(response_matrix)),
        "q_matrix": str(Path(q_matrix)),
        "output_dir": str(output_path),
        "seed": int(seed),
        "n_students": data.n_students,
        "n_items": data.n_items,
        "n_dimensions": data.n_dimensions,
        "options": method_options,
        "backend_summary": backend_summary,
    }
    (output_path / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    return metadata
