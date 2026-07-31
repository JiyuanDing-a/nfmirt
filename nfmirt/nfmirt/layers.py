import torch
import torch.nn as nn
import torch.nn.functional as F


class PosLinear(nn.Linear):
    """Linear layer with non-negative weight constraint.

    Applies the transformation ``2 * relu(-weight) + weight`` before
    the linear operation, ensuring all weights are non-negative while
    preserving the original weight values for any already-positive entries.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)
