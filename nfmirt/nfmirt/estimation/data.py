"""Validated matrix input shared by all estimator backends."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


PathLike = Union[str, Path]


@dataclass(frozen=True)
class EstimationData:
    """Binary response and Q matrices on a common item-by-dimension layout."""

    responses: np.ndarray
    q_matrix: np.ndarray

    @property
    def n_students(self) -> int:
        return int(self.responses.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.responses.shape[1])

    @property
    def n_dimensions(self) -> int:
        return int(self.q_matrix.shape[1])


def _read_numeric_csv(path: PathLike, label: str) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} file does not exist: {path}")
    frame = pd.read_csv(path)
    frame = frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed:")]
    if frame.empty:
        raise ValueError(f"{label} must not be empty.")
    try:
        return frame.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain only numeric values.") from error


def load_estimation_data(response_path: PathLike, q_matrix_path: PathLike) -> EstimationData:
    """Load and validate an N-by-J response matrix and a J-by-K Q-matrix."""
    responses = _read_numeric_csv(response_path, "Response matrix")
    q_matrix = _read_numeric_csv(q_matrix_path, "Q-matrix")

    if responses.ndim != 2 or q_matrix.ndim != 2:
        raise ValueError("Response and Q inputs must be two-dimensional matrices.")
    if responses.shape[1] != q_matrix.shape[0]:
        raise ValueError(
            "The number of response-matrix columns must equal the number of Q-matrix rows."
        )
    observed = responses[~np.isnan(responses)]
    if observed.size == 0 or not np.isin(observed, [0.0, 1.0]).all():
        raise ValueError("Observed responses must be binary values (0 or 1).")
    if not np.isfinite(q_matrix).all() or not np.isin(q_matrix, [0.0, 1.0]).all():
        raise ValueError("The Q-matrix must contain only 0 and 1.")
    if np.any(q_matrix.sum(axis=1) == 0):
        raise ValueError("Every item must measure at least one dimension.")
    if np.any(q_matrix.sum(axis=0) == 0):
        raise ValueError("Every dimension must be measured by at least one item.")
    if np.any(np.sum(~np.isnan(responses), axis=1) < 2):
        raise ValueError("Every student must have at least two observed responses.")
    if np.any(np.sum(~np.isnan(responses), axis=0) == 0):
        raise ValueError("Every item must have at least one observed response.")
    return EstimationData(responses=responses, q_matrix=q_matrix.astype(np.int32))


def to_long_responses(data: EstimationData) -> pd.DataFrame:
    """Convert observed matrix entries to the package's one-based long format."""
    student_indices, item_indices = np.where(~np.isnan(data.responses))
    return pd.DataFrame(
        {
            "user_id": student_indices + 1,
            "item_id": item_indices + 1,
            "score": data.responses[student_indices, item_indices].astype(np.int8),
        }
    )


def to_q_mapping(data: EstimationData) -> pd.DataFrame:
    """Convert a J-by-K Q-matrix to the package's one-based mapping format."""
    codes = [
        str((np.flatnonzero(row) + 1).tolist())
        for row in data.q_matrix
    ]
    return pd.DataFrame(
        {"item_id": np.arange(1, data.n_items + 1), "knowledge_code": codes}
    )
