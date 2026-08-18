import ast
import json
from collections.abc import Mapping, Sequence
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import norm, skewnorm
from torch.utils.data import DataLoader, TensorDataset


def _positive_integer(value, name: str) -> int:
    """Normalize a scalar while rejecting fractional or non-positive values."""
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if (
        not np.isfinite(numeric_value)
        or not numeric_value.is_integer()
        or numeric_value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")
    return int(numeric_value)


class QMatrixGenerator:
    """Generate Q-matrices for standard MIRT simulation designs.

    Supports independent (Ind), mixed (Mix), and between-item (Bet)
    designs for various dimension counts.

    Parameters
    ----------
    n_items : int
        Number of items (J).
    n_dims : int
        Number of knowledge dimensions (K).
    design : str, optional
        Design type: 'Ind', 'Mix', or 'Bet'. Default 'Mix'.
    """

    def __init__(self, n_items: int, n_dims: int, design: str = "Mix"):
        n_items = _positive_integer(n_items, "n_items")
        n_dims = _positive_integer(n_dims, "n_dims")
        if design not in {"Ind", "Mix", "Bet"}:
            raise ValueError("design must be one of: 'Ind', 'Mix', or 'Bet'.")
        self.n_items = n_items
        self.n_dims = n_dims
        self.design = design

    def generate(self) -> np.ndarray:
        """Generate the Q-matrix.

        Returns
        -------
        np.ndarray
            Binary matrix of shape (n_items, n_dims).
        """
        j, k = self.n_items, self.n_dims
        Q = np.zeros((j, k), dtype=np.int32)
        dtype = self.design

        if dtype == "Ind":
            if j < k:
                raise ValueError("An Ind design requires at least one item per dimension.")
            for dimension, item_indices in enumerate(np.array_split(np.arange(j), k)):
                Q[item_indices, dimension] = 1
        elif k == 3 and j == 30 and dtype == "Mix":
            Q[[0, 1, 2, 3, 4, 15, 16, 17, 18, 23, 24, 25, 26, 27, 28, 29], 0] = 1
            Q[[5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29], 1] = 1
            Q[[10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29], 2] = 1
        elif k == 3 and j == 30 and dtype == "Bet":
            Q[list(range(0, 8)) + list(range(16, 30)), 0] = 1
            Q[list(range(0, 16)) + list(range(24, 30)), 1] = 1
            Q[list(range(8, 30)), 2] = 1
        elif k == 5 and j == 50 and dtype == "Mix":
            Q[[0, 1, 2, 3, 4, 25, 26, 27, 37, 38, 39, 40, 41, 46, 47, 48, 49], 0] = 1
            Q[[5, 6, 7, 8, 9, 25, 26, 27, 28, 29, 30, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49], 1] = 1
            Q[[10, 11, 12, 13, 14, 28, 29, 30, 31, 32, 33, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49], 2] = 1
            Q[[15, 16, 17, 18, 19, 31, 32, 33, 34, 35, 36, 42, 43, 44, 45, 46, 47, 48, 49], 3] = 1
            Q[[20, 21, 22, 23, 24, 34, 35, 36, 37, 38, 39, 44, 45, 48, 49], 4] = 1
        elif k == 5 and j == 50 and dtype == "Bet":
            Q[list(range(0, 4)) + list(range(16, 24)) + list(range(32, 42)) + list(range(44, 50)), 0] = 1
            Q[list(range(0, 8)) + list(range(20, 28)) + list(range(36, 44)) + list(range(46, 50)), 1] = 1
            Q[list(range(4, 12)) + list(range(20, 32)) + list(range(40, 46)) + [48, 49], 2] = 1
            Q[list(range(8, 16)) + list(range(24, 36)) + list(range(40, 48)), 3] = 1
            Q[list(range(12, 20)) + list(range(28, 40)) + list(range(42, 50)), 4] = 1
        elif k == 15 and j == 150 and dtype == "Mix":
            Q[[0, 1, 2, 3, 4, 75, 76, 77, 87, 88, 89, 90, 91, 92, 135, 136, 137, 138, 139, 140, 141], 0] = 1
            Q[[5, 6, 7, 8, 9, 75, 76, 77, 78, 79, 80, 108, 109, 110, 111, 112, 113, 135, 136, 137, 138, 139, 140, 141], 1] = 1
            Q[[10, 11, 12, 13, 14, 78, 79, 80, 81, 82, 83, 108, 109, 110, 111, 112, 113, 114, 115, 116, 135, 136, 137, 138, 139, 140, 141], 2] = 1
            Q[[15, 16, 17, 18, 19, 81, 82, 83, 84, 85, 86, 111, 112, 113, 114, 115, 116, 117, 118, 119, 139, 140, 141, 142, 143, 144], 3] = 1
            Q[[20, 21, 22, 23, 24, 84, 85, 86, 87, 88, 89, 114, 115, 116, 117, 118, 119, 120, 121, 122, 139, 140, 141, 142, 143, 144], 4] = 1
            Q[[25, 26, 27, 28, 29, 90, 91, 92, 93, 94, 95, 114, 115, 116, 117, 118, 119, 120, 121, 122, 142, 143, 144, 145, 146, 147, 148, 149], 5] = 1
            Q[[30, 31, 32, 33, 34, 90, 91, 92, 93, 94, 95, 117, 118, 119, 120, 121, 122, 142, 143, 144, 145, 146, 147, 148, 149], 6] = 1
            Q[[35, 36, 37, 38, 39, 93, 94, 95, 96, 97, 98, 120, 121, 122, 123, 124, 125, 142, 143, 144, 145, 146, 147, 148, 149], 7] = 1
            Q[[40, 41, 42, 43, 44, 96, 97, 98, 99, 100, 101, 123, 124, 125, 126, 127, 128, 145, 146, 147, 148, 149], 8] = 1
            Q[[45, 46, 47, 48, 49, 96, 97, 98, 99, 100, 101, 123, 124, 125, 126, 127, 128, 145, 146, 147, 148, 149], 9] = 1
            Q[[50, 51, 52, 53, 54, 99, 105, 123, 131], 10] = 1
            Q[[55, 56, 57, 58, 59, 102, 103, 104, 105, 106, 107, 129, 130, 131, 132, 133, 134], 11] = 1
            Q[[60, 61, 62, 63, 64, 102, 103, 104, 105, 106, 107, 129, 130, 131, 132, 133, 134], 12] = 1
            Q[[65, 66, 67, 68, 69, 105, 106, 107, 108, 109, 110, 129, 130, 131, 132, 133, 134, 135, 136, 137], 13] = 1
            Q[[70, 71, 72, 73, 74, 108, 109, 110, 111, 112, 113, 132, 133, 134, 135, 136, 137], 14] = 1
        else:
            raise ValueError(
                f"Unsupported Q-matrix configuration: J={j}, K={k}, "
                f"design={dtype!r}. Ind supports J>=K; Mix supports "
                "(30, 3), (50, 5), and (150, 15); Bet supports "
                "(30, 3) and (50, 5)."
            )

        if np.any(Q.sum(axis=1) == 0):
            raise RuntimeError("Generated Q-matrix contains an unmapped item.")
        if np.any(Q.sum(axis=0) == 0):
            raise RuntimeError("Generated Q-matrix contains an unused dimension.")

        return Q

    def to_dataframe(self) -> pd.DataFrame:
        """Convert Q-matrix to a DataFrame with knowledge_code column.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns 'item_id' and 'knowledge_code'.
        """
        Q = self.generate()
        rows = []
        for i in range(self.n_items):
            codes = [d + 1 for d in range(self.n_dims) if Q[i, d] == 1]
            rows.append({
                'item_id': i + 1,
                'knowledge_code': json.dumps(codes)
            })
        return pd.DataFrame(rows)


def simulate_data(
    n_students: int,
    n_items: int,
    n_dims: int,
    design: str = "Mix",
    cor: float = 0.0,
    skew: float = 0.0,
    random_type: str = "non",
    seed: int = None,
) -> dict:
    """Simulate MIRT response data with a three-layer monotonic network.

    Generates student ability vectors (theta), item difficulty parameters (d),
    and binary response data according to a non-negative-weight neural
    response function.

    Parameters
    ----------
    n_students : int
        Number of students (N).
    n_items : int
        Number of items (J).
    n_dims : int
        Number of knowledge dimensions (K).
    design : str, optional
        Q-matrix design: 'Ind', 'Mix', or 'Bet'.
    cor : float, optional
        Equicorrelation among latent dimensions. It must define a positive-
        definite covariance matrix.
    skew : float, optional
        Skewness parameter for ability distribution.
    random_type : str, optional
        Randomization condition for true NN weights:
        - 'non': All weights = 1, biases = 0 (no randomness)
        - 'r_theta': Random W_theta and b_theta
        - 'r_P': Random W_logit and b_logit
        - 'r_all': Random W_theta, b_theta, W_logit, b_logit
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary containing:
        - 'y': np.ndarray (N, J) binary response matrix
        - 'theta': np.ndarray (N, K) true ability parameters
        - 'diff': np.ndarray (J,) true difficulty parameters
        - 'Qmatrix': np.ndarray (J, K) Q-matrix
        - 'train': pd.DataFrame training format (user_id, item_id, score)
        - 'Q': pd.DataFrame item-to-knowledge mapping
        - 'params': dict true NN weight/bias parameters
    """
    n_students = _positive_integer(n_students, "n_students")
    n_items = _positive_integer(n_items, "n_items")
    n_dims = _positive_integer(n_dims, "n_dims")
    if n_students < 2:
        raise ValueError("n_students must be at least 2 to assess item variance.")
    lower_correlation = -1.0 / (n_dims - 1) if n_dims > 1 else -1.0
    if not lower_correlation < cor < 1.0:
        raise ValueError(
            f"cor must be between {lower_correlation:.4g} and 1 for K={n_dims}."
        )
    if not np.isfinite(skew):
        raise ValueError("skew must be finite.")
    valid_random_types = {"non", "r_theta", "r_P", "r_all"}
    if random_type not in valid_random_types:
        raise ValueError(
            "random_type must be one of: 'non', 'r_theta', 'r_P', or 'r_all'."
        )

    rng = np.random.RandomState(seed)

    Q = QMatrixGenerator(n_items, n_dims, design).generate()

    sigma = np.eye(n_dims)
    if n_dims > 1:
        for i in range(n_dims):
            for j in range(n_dims):
                if i != j:
                    sigma[i, j] = cor

    latent_gaussian = rng.multivariate_normal(
        mean=np.zeros(n_dims), cov=sigma, size=n_students
    )
    if skew == 0:
        theta_true = latent_gaussian
    else:
        # A Gaussian copula preserves the dependence ordering while skew-normal
        # marginal transforms introduce a documented skewness condition.
        uniform_scores = np.clip(norm.cdf(latent_gaussian), 1e-12, 1 - 1e-12)
        theta_true = skewnorm.ppf(uniform_scores, a=skew)
        theta_true = (
            theta_true - theta_true.mean(axis=0, keepdims=True)
        ) / theta_true.std(axis=0, keepdims=True)

    b_true = rng.randn(n_items)

    if random_type == "non":
        W_theta = np.ones((n_dims, 1))
        b_theta = np.array([0.0])
        W_logit = np.array([1.0])
        b_logit = np.array([0.0])
    elif random_type == "r_theta":
        W_theta = rng.uniform(0, 5, (n_dims, 1))
        b_theta = rng.uniform(-1, 1, 1)
        W_logit = np.array([1.0])
        b_logit = np.array([0.0])
    elif random_type == "r_P":
        W_theta = np.ones((n_dims, 1))
        b_theta = np.array([0.0])
        W_logit = rng.uniform(0, 5, 1)
        b_logit = rng.uniform(-1, 1, 1)
    elif random_type == "r_all":
        W_theta = rng.uniform(0, 5, (n_dims, 1))
        b_theta = rng.uniform(-1, 1, 1)
        W_logit = rng.uniform(0, 5, 1)
        b_logit = rng.uniform(-1, 1, 1)

    W_diff = np.array([1.0])
    b_diff = np.array([0.0])

    P_true = np.zeros((n_students, n_items))
    for i in range(n_items):
        q_vec = Q[i, :].reshape(1, -1)
        theta_q = theta_true * q_vec
        theta_scalar = theta_q @ W_theta + b_theta
        diff_scaled = b_true[i] * W_diff + b_diff
        logit = (theta_scalar - diff_scaled) * W_logit + b_logit
        P_true[:, i] = expit(logit.flatten())

    y = rng.binomial(1, P_true)

    for _ in range(100):
        item_vars = y.var(axis=0)
        zero_var = np.where(item_vars == 0)[0]
        if len(zero_var) == 0:
            break
        for idx in zero_var:
            b_true[idx] = rng.randn()
            q_vec = Q[idx, :].reshape(1, -1)
            theta_q = theta_true * q_vec
            theta_scalar = theta_q @ W_theta + b_theta
            diff_scaled = b_true[idx] * W_diff + b_diff
            logit = (theta_scalar - diff_scaled) * W_logit + b_logit
            P_true[:, idx] = expit(logit.flatten())
            y[:, idx] = rng.binomial(1, P_true[:, idx])

    zero_variance_items = np.flatnonzero(y.var(axis=0) == 0)
    if zero_variance_items.size:
        raise RuntimeError(
            "Unable to simulate variable responses for item indices: "
            f"{zero_variance_items.tolist()}."
        )

    Q_df = QMatrixGenerator(n_items, n_dims, design).to_dataframe()
    train_df = pd.DataFrame(
        {
            "user_id": np.repeat(np.arange(1, n_students + 1), n_items),
            "item_id": np.tile(np.arange(1, n_items + 1), n_students),
            "score": y.reshape(-1).astype(np.int8),
        }
    )
    train_df = train_df.iloc[rng.permutation(len(train_df))].reset_index(drop=True)

    all_params = {
        'W_theta': W_theta,
        'b_theta': b_theta,
        'W_diff': W_diff,
        'b_diff': b_diff,
        'W_logit': W_logit,
        'b_logit': b_logit,
    }

    return {
        'y': y,
        'theta': theta_true,
        'diff': b_true,
        'Qmatrix': Q,
        'train': train_df,
        'Q': Q_df,
        'params': all_params,
    }


def parse_knowledge_codes(value, knowledge_n: Optional[int] = None) -> list:
    """Safely parse and validate one item's one-based dimension codes."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"Invalid knowledge-code value: {value!r}.") from error
    if isinstance(value, (int, np.integer)):
        value = [int(value)]
    if (
        not isinstance(value, (Sequence, np.ndarray, pd.Series))
        or isinstance(value, (bytes, bytearray))
    ):
        raise TypeError("Knowledge codes must be an integer or a sequence of integers.")

    codes = []
    for code in value:
        if not isinstance(code, (int, np.integer)):
            raise TypeError(f"Knowledge code {code!r} is not an integer.")
        code = int(code)
        if code <= 0 or (knowledge_n is not None and code > knowledge_n):
            raise ValueError(
                f"Knowledge code {code} is outside the valid one-based range."
            )
        codes.append(code)
    if not codes:
        raise ValueError("Every item must measure at least one dimension.")
    return sorted(set(codes))


def item_mapping_from_frame(
    frame: pd.DataFrame,
    knowledge_n: Optional[int] = None,
) -> Dict[int, list]:
    """Create a validated item-to-dimension mapping from a Q DataFrame."""
    required = {"item_id", "knowledge_code"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Q DataFrame is missing columns: {sorted(missing)}.")
    if frame.empty:
        raise ValueError("Q DataFrame must not be empty.")
    mapping = {}
    for row in frame.itertuples(index=False):
        raw_item_id = getattr(row, "item_id")
        try:
            numeric_item_id = float(raw_item_id)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid item_id: {raw_item_id!r}.") from error
        if not np.isfinite(numeric_item_id) or not numeric_item_id.is_integer():
            raise ValueError(f"item_id must be a finite integer: {raw_item_id!r}.")
        item_id = int(numeric_item_id)
        if item_id <= 0:
            raise ValueError("item_id values must be positive and one-based.")
        if item_id in mapping:
            raise ValueError(f"Duplicate item_id in Q DataFrame: {item_id}.")
        mapping[item_id] = parse_knowledge_codes(
            getattr(row, "knowledge_code"), knowledge_n
        )
    return mapping


def split_response_data(
    frame: pd.DataFrame,
    validation_fraction: float = 0.1,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split responses while retaining every student and item in training."""
    frame = frame.reset_index(drop=True)
    required = {"user_id", "item_id", "score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Response data is missing columns: {sorted(missing)}.")
    if frame.empty:
        raise ValueError("Response data must not be empty.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    rng = np.random.RandomState(seed)
    validation_indices = []
    for _, group in frame.groupby("user_id", sort=False):
        validation_count = min(
            max(1, int(round(len(group) * validation_fraction))),
            len(group) - 1,
        )
        if validation_count <= 0:
            raise ValueError("Each student must have at least two responses.")
        validation_indices.extend(
            rng.choice(group.index.to_numpy(), validation_count, replace=False)
        )

    validation_mask = frame.index.isin(validation_indices)
    train_frame = frame.loc[~validation_mask].copy()
    validation_frame = frame.loc[validation_mask].copy()

    missing_items = set(frame["item_id"]) - set(train_frame["item_id"])
    for item_id in missing_items:
        move_index = validation_frame.index[
            validation_frame["item_id"] == item_id
        ][0]
        train_frame = pd.concat([train_frame, frame.loc[[move_index]]])
        validation_frame = validation_frame.drop(index=move_index)

    if validation_frame.empty:
        raise ValueError("The requested split produced an empty validation set.")
    return (
        train_frame.sample(frac=1, random_state=seed).reset_index(drop=True),
        validation_frame.reset_index(drop=True),
    )


def build_data_loaders(
    responses: pd.DataFrame,
    q_frame: pd.DataFrame,
    knowledge_n: int,
    *,
    batch_size: int = 32,
    validation_fraction: float = 0.1,
    seed: Optional[int] = None,
):
    """Validate tabular inputs and build reproducible train/validation loaders."""
    mapping = item_mapping_from_frame(q_frame, knowledge_n)
    required = {"user_id", "item_id", "score"}
    missing = required.difference(responses.columns)
    if missing:
        raise ValueError(f"Response data is missing columns: {sorted(missing)}.")
    if responses.empty:
        raise ValueError("Response data must not be empty.")
    try:
        user_ids = responses["user_id"].astype(float).to_numpy()
        item_ids = responses["item_id"].astype(float).to_numpy()
    except (TypeError, ValueError) as error:
        raise ValueError("User and item IDs must be numeric integers.") from error
    if not np.isfinite(user_ids).all() or not np.isfinite(item_ids).all():
        raise ValueError("User and item IDs must be finite.")
    if not np.equal(user_ids, np.floor(user_ids)).all():
        raise ValueError("User IDs must be integers.")
    if not np.equal(item_ids, np.floor(item_ids)).all():
        raise ValueError("Item IDs must be integers.")
    normalized_responses = responses.copy()
    normalized_responses["user_id"] = user_ids.astype(np.int64)
    normalized_responses["item_id"] = item_ids.astype(np.int64)
    if normalized_responses.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Response data contains duplicate user-item pairs.")

    user_set = set(normalized_responses["user_id"])
    item_set = set(normalized_responses["item_id"])
    if user_set != set(range(1, max(user_set) + 1)):
        raise ValueError("User IDs must be contiguous and one-based.")
    if item_set != set(range(1, max(item_set) + 1)):
        raise ValueError("Item IDs must be contiguous and one-based.")
    if set(mapping) != item_set:
        raise ValueError("The Q mapping must contain exactly the response items.")
    train_frame, validation_frame = split_response_data(
        normalized_responses,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    train_loader = transform(
        train_frame["user_id"].to_numpy(),
        train_frame["item_id"].to_numpy(),
        mapping,
        train_frame["score"].to_numpy(),
        batch_size,
        knowledge_n,
        shuffle=True,
        seed=seed,
    )
    validation_loader = transform(
        validation_frame["user_id"].to_numpy(),
        validation_frame["item_id"].to_numpy(),
        mapping,
        validation_frame["score"].to_numpy(),
        batch_size,
        knowledge_n,
        shuffle=False,
    )
    return train_loader, validation_loader


def transform(
    user,
    item,
    item2knowledge,
    score,
    batch_size,
    knowledge_n,
    *,
    shuffle: bool = False,
    seed: Optional[int] = None,
):
    """Build a DataLoader from user-item-score data.

    Parameters
    ----------
    user : array-like
        User IDs (1-indexed).
    item : array-like
        Item IDs (1-indexed).
    item2knowledge : dict
        Mapping from item ID (int) to list of knowledge codes.
    score : array-like
        Binary response scores.
    batch_size : int
        Batch size for the DataLoader.
    knowledge_n : int
        Total number of knowledge dimensions.

    Returns
    -------
    DataLoader
    """
    if not isinstance(item2knowledge, Mapping):
        raise TypeError("item2knowledge must be a mapping.")
    if batch_size <= 0 or knowledge_n <= 0:
        raise ValueError("batch_size and knowledge_n must be positive.")

    user_array = np.asarray(user)
    item_array = np.asarray(item)
    try:
        score_array = np.asarray(score, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Scores must be numeric binary values.") from error
    if not (len(user_array) == len(item_array) == len(score_array)):
        raise ValueError("user, item, and score must have equal lengths.")
    if user_array.ndim != 1 or item_array.ndim != 1 or score_array.ndim != 1:
        raise ValueError("user, item, and score must be one-dimensional.")
    if len(user_array) == 0:
        raise ValueError("Response data must not be empty.")
    try:
        numeric_users = user_array.astype(np.float64)
        numeric_items = item_array.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("User and item IDs must be numeric integers.") from error
    if not np.isfinite(numeric_users).all() or not np.isfinite(numeric_items).all():
        raise ValueError("User and item IDs must be finite.")
    if not np.equal(numeric_users, np.floor(numeric_users)).all():
        raise ValueError("User IDs must be integers.")
    if not np.equal(numeric_items, np.floor(numeric_items)).all():
        raise ValueError("Item IDs must be integers.")
    user_array = numeric_users.astype(np.int64)
    item_array = numeric_items.astype(np.int64)
    if np.any(user_array <= 0) or np.any(item_array <= 0):
        raise ValueError("User and item IDs must be positive and one-based.")
    if not np.isin(score_array, [0.0, 1.0]).all():
        raise ValueError("Scores must be binary values (0 or 1).")

    normalized_mapping = {}
    for key, value in item2knowledge.items():
        try:
            numeric_item_id = float(key)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid item mapping key: {key!r}.") from error
        if not np.isfinite(numeric_item_id) or not numeric_item_id.is_integer():
            raise ValueError(f"Item mapping key must be an integer: {key!r}.")
        item_id = int(numeric_item_id)
        if item_id <= 0:
            raise ValueError("Item mapping keys must be positive and one-based.")
        if item_id in normalized_mapping:
            raise ValueError(f"Duplicate item mapping after normalization: {item_id}.")
        normalized_mapping[item_id] = parse_knowledge_codes(value, knowledge_n)
    unknown_items = sorted(set(item_array) - set(normalized_mapping))
    if unknown_items:
        raise ValueError(f"No Q-matrix mapping for item IDs: {unknown_items}.")

    knowledge_emb = torch.zeros((len(item_array), knowledge_n), dtype=torch.float32)
    for row_index, item_id in enumerate(item_array):
        codes = normalized_mapping[item_id]
        knowledge_emb[row_index, torch.tensor(codes) - 1] = 1.0

    data_set = TensorDataset(
        torch.from_numpy(user_array) - 1,
        torch.from_numpy(item_array) - 1,
        knowledge_emb,
        torch.from_numpy(score_array),
    )
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )
