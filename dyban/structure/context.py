from collections import deque

import numpy as np
import torch
from torch import nn


class StructureContextTracker:

    def __init__(
        self,
        num_nodes: int,
        recent_window: int = 32,
        log_scale: bool = True,
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.recent_window = int(recent_window)
        self.log_scale = bool(log_scale)
        self.neighbors = [set() for _ in range(self.num_nodes)]
        self.recent_neighbors = [
            deque(maxlen=self.recent_window) for _ in range(self.num_nodes)
        ]

    def _transform(self, value: float) -> float:
        value = max(float(value), 0.0)
        if self.log_scale:
            return float(np.log1p(value))
        return value

    def get_features(
        self,
        src_ids: torch.Tensor,
        dst_ids: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        src_list = src_ids.detach().cpu().tolist()
        dst_list = dst_ids.detach().cpu().tolist()
        features = np.zeros((len(src_list), 3), dtype=np.float32)

        for i, (src, dst) in enumerate(zip(src_list, dst_list)):
            src_neighbors = self.neighbors[src]
            dst_neighbors = self.neighbors[dst]
            common_neighbors = len(src_neighbors & dst_neighbors)
            src_unique_recent = len(set(self.recent_neighbors[src]))
            dst_unique_recent = len(set(self.recent_neighbors[dst]))
            features[i, 0] = self._transform(common_neighbors)
            features[i, 1] = self._transform(src_unique_recent)
            features[i, 2] = self._transform(dst_unique_recent)

        return torch.from_numpy(features).to(device)

    def update(self, src_ids: torch.Tensor, dst_ids: torch.Tensor) -> None:
        src_list = src_ids.detach().cpu().tolist()
        dst_list = dst_ids.detach().cpu().tolist()

        for src, dst in zip(src_list, dst_list):
            self.neighbors[src].add(dst)
            self.neighbors[dst].add(src)
            self.recent_neighbors[src].append(dst)
            self.recent_neighbors[dst].append(src)


class StructureEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 64,
        output_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, struct_features: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(struct_features))
