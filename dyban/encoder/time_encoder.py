import numpy as np
import torch
from torch import nn
from torch_geometric.nn import Linear


class TimeEncoder(nn.Module):

    def __init__(self, dimension: int, time_unit: int = 86400, trainable: bool = True):
        super().__init__()
        self.dimension = dimension
        self.time_unit = time_unit
        self.w = Linear(1, dimension)
        self.trainable = trainable
        self.reset_parameters()

    def reset_parameters(self):
        w = 1 / 10 ** np.linspace(0, 1.5, self.dimension)
        w = torch.from_numpy(w).view(self.dimension, -1)
        self.w.weight = nn.Parameter(w.to(torch.float))
        self.w.bias = nn.init.zeros_(self.w.bias)

        if not self.trainable:
            self.w.weight.requires_grad = False
            self.w.bias.requires_grad = False

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float()
        return torch.cos(self.w(t))
