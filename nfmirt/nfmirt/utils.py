import os
import random
import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)


PathLike = Union[str, os.PathLike]


def save_model(model: torch.nn.Module, filepath: PathLike) -> None:
    """Save model state dict to disk."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    logger.info("Saved model parameters to %s", path)


def load_model(
    model: torch.nn.Module,
    filepath: PathLike,
    map_location: Optional[Union[str, torch.device]] = None,
) -> torch.nn.Module:
    """Load model state dict from disk."""
    try:
        state_dict = torch.load(
            filepath,
            map_location=map_location,
            weights_only=True,
        )
    except TypeError:  # PyTorch < 2.0 does not expose ``weights_only``.
        state_dict = torch.load(filepath, map_location=map_location)
    model.load_state_dict(state_dict)
    logger.info("Loaded model parameters from %s", filepath)
    return model


def set_random_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
