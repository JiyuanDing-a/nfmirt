"""Response parsing and train-validation splits for ECPE."""

import ast
from collections.abc import Mapping, Sequence
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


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
    """Build batches from one-based IDs, dimension codes, and binary scores."""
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
