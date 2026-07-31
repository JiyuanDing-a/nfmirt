import logging
import torch
import os

logger = logging.getLogger(__name__)


def save_model(model, filepath: str):
    """Save model state dict to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    logger.info("save parameters to %s" % filepath)


def load_model(model, filepath: str, map_location=None):
    """Load model state dict from disk."""
    model.load_state_dict(torch.load(filepath, map_location=map_location))
    logger.info("load parameters from %s" % filepath)
