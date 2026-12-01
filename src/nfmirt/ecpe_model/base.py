"""Training and parameter exports for ECPE cross-validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch import nn
from tqdm import tqdm

from .network import Net
from .utils import save_model, set_random_seed


class BaseMIRT:
    """Training implementation used by the ECPE NFMIRT estimator."""

    model_name = "base"

    def __init__(
        self,
        knowledge_n: int,
        exer_n: int,
        student_n: int,
        *,
        seed: Optional[int] = None,
        deterministic: bool = False,
    ) -> None:
        super().__init__()
        knowledge_n = self._positive_integer(knowledge_n, "knowledge_n")
        exer_n = self._positive_integer(exer_n, "exer_n")
        student_n = self._positive_integer(student_n, "student_n")

        if seed is not None:
            set_random_seed(seed, deterministic=deterministic)

        self.knowledge_n = knowledge_n
        self.exer_n = exer_n
        self.student_n = student_n
        self.nirt_net = Net(self.knowledge_n, self.exer_n, self.student_n)

        self.best_epoch_: Optional[int] = None
        self.best_loss_: Optional[float] = None
        self.checkpoint_path_: Optional[Path] = None
        self.history_: Optional[pd.DataFrame] = None

    @staticmethod
    def _positive_integer(value, name: str) -> int:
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

    def _validate_experiment_metadata(
        self,
        user_n: Optional[int],
        k: Optional[int],
    ) -> None:
        if (
            user_n is not None
            and self._positive_integer(user_n, "user_n") != self.student_n
        ):
            raise ValueError("user_n must match the model's configured student_n.")
        if k is not None and self._positive_integer(k, "k") != self.knowledge_n:
            raise ValueError("k must match the model's configured knowledge_n.")

    @staticmethod
    def _default_run_name(
        user_n: Optional[int],
        cor: float,
        k: Optional[int],
        design: str,
        skew: float,
    ) -> str:
        return f"N{user_n}_cor{cor}_K{k}_{design}_skew{skew}"

    def _artifact_directories(
        self,
        model_dir: Union[str, Path],
        result_dir: Union[str, Path],
        run_name: str,
        replication: int,
    ) -> Tuple[Path, Path]:
        self._validate_run_name(run_name)
        replication = self._positive_integer(replication, "replication")
        suffix = Path(run_name) / f"replication_{replication}" / self.model_name
        return Path(model_dir) / suffix, Path(result_dir) / suffix

    @staticmethod
    def _validate_run_name(run_name: str) -> None:
        invalid_characters = set('<>:"/\\|?*')
        if (
            not isinstance(run_name, str)
            or not run_name.strip()
            or run_name in {".", ".."}
            or any(character in invalid_characters for character in run_name)
        ):
            raise ValueError("run_name must be a non-empty path-safe name.")

    def _fit(
        self,
        train_data: Iterable,
        val_data: Iterable,
        optimizer: torch.optim.Optimizer,
        *,
        epochs: int,
        device: Union[str, torch.device],
        patience: int,
        epsilon: float,
        model_dir: Union[str, Path],
        result_dir: Union[str, Path],
        run_name: str,
        replication: int,
        scheduler=None,
        l2_embed_coef: float = 0.0,
        theta_mean_penalty: float = 0.0,
        save_all_checkpoints: bool = False,
        verbose: bool = True,
    ) -> int:
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if patience <= 0:
            raise ValueError("patience must be positive.")
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative.")
        if l2_embed_coef < 0 or theta_mean_penalty < 0:
            raise ValueError("Regularization coefficients must be non-negative.")

        target_device = torch.device(device)
        self.nirt_net = self.nirt_net.to(target_device)
        loss_function = nn.BCEWithLogitsLoss()
        checkpoint_dir, diagnostics_dir = self._artifact_directories(
            model_dir, result_dir, run_name, replication
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        diagnostics_dir.mkdir(parents=True, exist_ok=True)

        best_loss = np.inf
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0
        history = []

        for epoch_index in range(epochs):
            self.nirt_net.train()
            train_losses = []
            train_true, train_pred = [], []

            for batch in tqdm(
                train_data,
                desc=f"Epoch {epoch_index + 1}",
                disable=not verbose,
            ):
                user_id, item_id, knowledge_emb, target = self._move_batch(
                    batch, target_device
                )
                logits = self.nirt_net.logits(user_id, item_id, knowledge_emb)
                prediction = torch.sigmoid(logits)
                bce_loss = loss_function(logits, target)

                regularization = torch.zeros((), device=target_device)
                if l2_embed_coef:
                    batch_user_ids = torch.unique(user_id)
                    batch_item_ids = torch.unique(item_id)
                    regularization = regularization + l2_embed_coef * (
                        self.nirt_net.a(batch_user_ids).pow(2).mean()
                        + self.nirt_net.b(batch_item_ids).pow(2).mean()
                    )
                if theta_mean_penalty:
                    theta_mean = self.nirt_net.get_theta_mean(user_id)
                    regularization = regularization + (
                        theta_mean_penalty * theta_mean.pow(2).mean()
                    )

                loss = bce_loss + regularization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(float(loss.detach().cpu()))
                train_pred.extend(prediction.detach().cpu().tolist())
                train_true.extend(target.detach().cpu().tolist())

            if not train_losses:
                raise ValueError("train_data produced no batches.")

            self.nirt_net.eval()
            val_losses = []
            val_true, val_pred = [], []
            with torch.no_grad():
                for batch in tqdm(val_data, desc="Validation", disable=not verbose):
                    user_id, item_id, knowledge_emb, target = self._move_batch(
                        batch, target_device
                    )
                    logits = self.nirt_net.logits(user_id, item_id, knowledge_emb)
                    prediction = torch.sigmoid(logits)
                    val_losses.append(float(loss_function(logits, target).cpu()))
                    val_pred.extend(prediction.cpu().tolist())
                    val_true.extend(target.cpu().tolist())

            if not val_losses:
                raise ValueError("val_data produced no batches.")

            train_loss = float(np.mean(train_losses))
            val_loss = float(np.mean(val_losses))
            if not np.isfinite(train_loss) or not np.isfinite(val_loss):
                raise FloatingPointError(
                    "Training produced a non-finite loss; check data and learning rate."
                )
            train_accuracy = accuracy_score(
                train_true, np.asarray(train_pred) >= 0.5
            )
            val_accuracy = accuracy_score(val_true, np.asarray(val_pred) >= 0.5)

            previous_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            history.append(
                {
                    "epoch": epoch_index + 1,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                    "learning_rate": current_lr,
                }
            )

            if save_all_checkpoints:
                save_model(
                    self.nirt_net,
                    checkpoint_dir / f"epoch_{epoch_index + 1:04d}.pt",
                )

            improvement = best_loss - val_loss
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch_index + 1
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in self.nirt_net.state_dict().items()
                }
                save_model(self.nirt_net, checkpoint_dir / "best.pt")

            if improvement >= epsilon:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if verbose and current_lr < previous_lr:
                print(
                    f"Learning rate reduced at epoch {epoch_index + 1}: "
                    f"{previous_lr:.2e} -> {current_lr:.2e}"
                )

            if epochs_without_improvement >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch_index + 1}.")
                break

        if best_state is None:
            raise RuntimeError("Training completed without a valid model state.")

        self.nirt_net.load_state_dict(best_state)
        self.nirt_net.eval()
        self.best_epoch_ = best_epoch
        self.best_loss_ = best_loss
        self.checkpoint_path_ = checkpoint_dir / "best.pt"
        self.history_ = pd.DataFrame(history)
        self.history_.to_csv(diagnostics_dir / "training_history.csv", index=False)
        with (diagnostics_dir / "summary.json").open("w", encoding="utf-8") as file:
            json.dump(
                {"best_epoch": best_epoch, "best_validation_loss": best_loss},
                file,
                indent=2,
            )
        return best_epoch

    @staticmethod
    def _move_batch(batch, device: torch.device):
        user_id, item_id, knowledge_emb, target = batch
        return (
            user_id.to(device=device, dtype=torch.long),
            item_id.to(device=device, dtype=torch.long),
            knowledge_emb.to(device=device, dtype=torch.float32),
            target.to(device=device, dtype=torch.float32),
        )

    def get_alpha(
        self,
        user_n: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> Dict[int, list]:
        """Return bounded ability vectors, keyed by one-based student ID."""
        count = (
            self.student_n
            if user_n is None
            else self._positive_integer(user_n, "user_n")
        )
        if not 0 < count <= self.student_n:
            raise ValueError("user_n must be between 1 and the configured student_n.")
        target_device = torch.device(device)
        self.nirt_net = self.nirt_net.to(target_device)
        self.nirt_net.eval()
        with torch.no_grad():
            values = self.nirt_net.constrained_theta(
                torch.arange(count, device=target_device)
            ).cpu().tolist()
        return {index + 1: value for index, value in enumerate(values)}

    def get_exer(
        self,
        exer_n: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        *,
        effective: bool = True,
    ) -> Dict[int, list]:
        """Return effective difficulties or pre-projection item embeddings."""
        count = (
            self.exer_n
            if exer_n is None
            else self._positive_integer(exer_n, "exer_n")
        )
        if not 0 < count <= self.exer_n:
            raise ValueError("exer_n must be between 1 and the configured exer_n.")
        target_device = torch.device(device)
        self.nirt_net = self.nirt_net.to(target_device)
        self.nirt_net.eval()
        item_ids = torch.arange(count, device=target_device)
        with torch.no_grad():
            values = (
                self.nirt_net.effective_difficulty(item_ids)
                if effective
                else self.nirt_net.item_embedding(item_ids)
            ).cpu().tolist()
        return {index + 1: value for index, value in enumerate(values)}
