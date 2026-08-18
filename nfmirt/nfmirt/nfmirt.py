"""Regularized neural multidimensional item-response model."""

from pathlib import Path
from typing import Optional, Union

import torch

from .base import BaseMIRT

WEIGHT_DECAY = 1e-3
L2_EMBED_COEF = 5e-4
THETA_MEAN_PENALTY = 5e-3
LR_FACTOR = 0.5
LR_PATIENCE = 2
LR_MIN = 1e-7


class NFMIRT(BaseMIRT):
    """Fit a regularized monotonic neural MIRT model.

    Regularization combines AdamW weight decay, an explicit embedding L2
    penalty, and a separate zero-mean constraint for every ability dimension.
    A plateau scheduler adapts the learning rate before the default early-stop
    window is exhausted.
    """

    model_name = "nfmirt"

    def train(
        self,
        train_data,
        val_data,
        epoch: int = 100,
        device: Union[str, torch.device] = "cpu",
        lr: float = 5e-3,
        patience: int = 5,
        epsilon: float = 1e-3,
        weight_decay: float = WEIGHT_DECAY,
        l2_embed_coef: float = L2_EMBED_COEF,
        theta_mean_penalty: float = THETA_MEAN_PENALTY,
        lr_factor: float = LR_FACTOR,
        lr_patience: int = LR_PATIENCE,
        lr_min: float = LR_MIN,
        model_dir: Union[str, Path] = "model",
        result_dir: Union[str, Path] = "result",
        user_n: Optional[int] = None,
        cor: float = 0.0,
        e: int = 1,
        k: Optional[int] = None,
        design: str = "Mix",
        skew: float = 0.0,
        run_name: Optional[str] = None,
        save_all_checkpoints: bool = False,
        verbose: bool = True,
        **legacy_metadata,
    ) -> int:
        """Train NFMIRT and restore the state with minimum validation loss.

        ``type`` is accepted as a legacy keyword alias for ``design``.
        By default, only ``best.pt`` is retained to avoid checkpoint bloat.
        """
        if "type" in legacy_metadata:
            design = legacy_metadata.pop("type")
        if legacy_metadata:
            unexpected = ", ".join(sorted(legacy_metadata))
            raise TypeError(f"Unexpected keyword argument(s): {unexpected}")
        if lr <= 0 or weight_decay < 0:
            raise ValueError("lr must be positive and weight_decay non-negative.")
        if not 0 < lr_factor < 1:
            raise ValueError("lr_factor must be between 0 and 1.")
        if lr_patience < 0 or lr_min < 0:
            raise ValueError("lr_patience and lr_min must be non-negative.")
        self._validate_experiment_metadata(user_n, k)

        run_name = run_name or self._default_run_name(
            user_n or self.student_n,
            cor,
            k or self.knowledge_n,
            design,
            skew,
        )
        self.nirt_net = self.nirt_net.to(device)
        optimizer = torch.optim.AdamW(
            self.nirt_net.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=lr_factor,
            patience=lr_patience,
            min_lr=lr_min,
        )
        return self._fit(
            train_data,
            val_data,
            optimizer,
            epochs=epoch,
            device=device,
            patience=patience,
            epsilon=epsilon,
            model_dir=model_dir,
            result_dir=result_dir,
            run_name=run_name,
            replication=e,
            scheduler=scheduler,
            l2_embed_coef=l2_embed_coef,
            theta_mean_penalty=theta_mean_penalty,
            save_all_checkpoints=save_all_checkpoints,
            verbose=verbose,
        )
