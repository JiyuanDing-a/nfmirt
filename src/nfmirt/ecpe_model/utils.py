import logging
import os
import random
from pathlib import Path
from typing import Union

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
