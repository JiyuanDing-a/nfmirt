"""NFMIRT response network for simulation and full-data estimation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PositiveLinear(nn.Linear):
    """Apply a linear transformation with non-negative effective weights."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(torch.neg(self.weight)) + self.weight
        return F.linear(inputs, weight, self.bias)


class NFMIRT(nn.Module):
    """Response network for the simulation studies and full-data empirical fits."""

    def __init__(self, dimensions: int, items: int, persons: int):
        super().__init__()
        # Layer initialization uses the seeded PyTorch random-number stream.
        self.a = nn.Embedding(persons, dimensions)
        self.b = nn.Embedding(items, 1)
        self.prednet_full3 = PositiveLinear(dimensions, 1)
        self.prednet_full33 = PositiveLinear(1, 1)
        self.prednet_full333 = PositiveLinear(1, 1)
        for name, parameter in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(parameter)

    def forward(self, user: torch.Tensor, item: torch.Tensor,
                knowledge: torch.Tensor) -> torch.Tensor:
        theta = torch.tanh(self.a(user)) * 4
        theta = self.prednet_full3(theta * knowledge)
        difficulty = self.prednet_full33(torch.tanh(self.b(item)) * 4)
        return torch.sigmoid(self.prednet_full333(theta - difficulty)).view(-1)

    def theta_mean(self, user: torch.Tensor) -> torch.Tensor:
        return (torch.tanh(self.a(user)) * 4).mean()
