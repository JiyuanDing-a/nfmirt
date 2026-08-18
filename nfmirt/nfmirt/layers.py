import torch
import torch.nn as nn
import torch.nn.functional as F


class PosLinear(nn.Linear):
    """Linear layer with non-negative weight constraint.

    The effective weight is ``2 * relu(-weight) + weight``. The transformation
    is non-negative and preserves the original version's gradient at zero.
    Exposing it as a method keeps inference and parameter reporting consistent.
    """

    def effective_weight(self) -> torch.Tensor:
        """Return the non-negative weight used by the forward pass."""
        return 2.0 * F.relu(-self.weight) + self.weight

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.effective_weight(), self.bias)
