"""Unregularized neural multidimensional item-response model."""

from pathlib import Path
from typing import Optional, Union

import torch
from EduCDM import CDM

from .base import BaseMIRT


class NIRT(BaseMIRT, CDM):
    """Fit the monotonic neural MIRT model with the Adam optimizer."""

    model_name = "nirt"

    def train(
        self,
        train_data,
        val_data,
        user_n: Optional[int] = None,
        cor: float = 0.0,
        e: int = 1,
        k: Optional[int] = None,
        design: str = "Mix",
        skew: float = 0.0,
        epoch: int = 100,
        device: Union[str, torch.device] = "cpu",
        lr: float = 5e-4,
        patience: int = 5,
        epsilon: float = 1e-3,
        model_dir: Union[str, Path] = "model",
        result_dir: Union[str, Path] = "result",
        run_name: Optional[str] = None,
        save_all_checkpoints: bool = False,
        verbose: bool = True,
        **legacy_metadata,
    ) -> int:
        """Train NIRT and restore the state with minimum validation loss.

        ``type`` is accepted as a legacy keyword alias for ``design``.
        By default, only ``best.pt`` is retained to avoid checkpoint bloat.
        """
        if "type" in legacy_metadata:
            design = legacy_metadata.pop("type")
        if legacy_metadata:
            unexpected = ", ".join(sorted(legacy_metadata))
            raise TypeError(f"Unexpected keyword argument(s): {unexpected}")
        if lr <= 0:
            raise ValueError("lr must be positive.")
        self._validate_experiment_metadata(user_n, k)

        run_name = run_name or self._default_run_name(
            user_n or self.student_n,
            cor,
            k or self.knowledge_n,
            design,
            skew,
        )
        self.nirt_net = self.nirt_net.to(device)
        optimizer = torch.optim.Adam(self.nirt_net.parameters(), lr=lr)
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
            save_all_checkpoints=save_all_checkpoints,
            verbose=verbose,
        )
