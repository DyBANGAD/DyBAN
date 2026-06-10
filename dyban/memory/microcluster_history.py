from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import Linear

from .history import History


class MicroClusterHistory(History):

    def __init__(
        self,
        num_nodes: int,
        num_timeslots: int,
        dimension: int,
        device: str = "cpu",
        history_retrieve: str = "last",
        history_decay_beta: float = 0.5,
        history_last_weight: float = 0.5,
        recurrent: str = "gru",
        num_clusters: int = 4,
        radius: float = 0.35,
        eta: float = 0.2,
        weight_decay: float = 0.99,
        replace_policy: str = "oldest_or_lightest",
    ):

        super().__init__(
            num_nodes=num_nodes,
            num_timeslots=num_timeslots,
            dimension=dimension,
            device=device,
            history_retrieve=history_retrieve,
            history_decay_beta=history_decay_beta,
            history_last_weight=history_last_weight,
            recurrent=recurrent,
        )

        if num_clusters <= 0:
            raise ValueError("num_clusters must be positive")
        if not 0.0 < eta <= 1.0:
            raise ValueError("eta must be in (0, 1]")
        if not 0.0 < weight_decay <= 1.0:
            raise ValueError("weight_decay must be in (0, 1]")

        self.num_clusters = num_clusters
        self.radius = radius
        self.eta_cluster = eta
        self.cluster_decay = weight_decay
        self.replace_policy = replace_policy

        self.register_buffer(
            "centroids",
            torch.zeros(num_nodes, num_clusters, dimension, device=device),
        )
        self.register_buffer(
            "cluster_weights",
            torch.zeros(num_nodes, num_clusters, device=device),
        )
        self.register_buffer(
            "cluster_step",
            torch.zeros(num_nodes, num_clusters, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "cluster_valid",
            torch.zeros(num_nodes, num_clusters, dtype=torch.bool, device=device),
        )
        self.register_buffer(
            "node_step",
            torch.zeros(num_nodes, dtype=torch.long, device=device),
        )

        self.query_proj = nn.Linear(dimension, dimension)
        self.key_proj = nn.Linear(dimension, dimension)
        self._attn_scale = dimension**0.5

    def set_history(self, node_idxs, values, timestamps=None):

        super().set_history(node_idxs, values, timestamps)

        self._update_clusters(node_idxs.long(), values.data)

    def forward(
        self,
        x,
        idx,
        update=True,
        update_gate=None,
        retrieve_gate=None,
        residual_strength=0.5,
        timestamps=None,
        behavior_repr=None,
        **kwargs,
    ):

        return super().forward(
            x,
            idx,
            update=update,
            update_gate=update_gate,
            retrieve_gate=retrieve_gate,
            residual_strength=residual_strength,
            timestamps=timestamps,
        )

    def _update_clusters(self, node_idxs: Tensor, values: Tensor) -> None:

        B = node_idxs.size(0)
        if B == 0:
            return

        unique_ids = torch.unique(node_idxs)
        if unique_ids.numel() < B:
            for i in range(B):
                self._update_clusters(node_idxs[i : i + 1], values[i : i + 1])
            return

        nearest_idx, distance, has_valid = self._nearest_cluster(node_idxs, values)
        replacement_idx = self._replacement_index(node_idxs)

        match = has_valid & (distance <= self.radius)
        target_idx = torch.where(match, nearest_idx, replacement_idx)

        old = self.centroids[node_idxs, target_idx]
        eta_val = torch.where(
            match.unsqueeze(1),
            values.new_full((B, 1), self.eta_cluster),
            values.new_ones(B, 1),
        )
        updated = old + eta_val * (values - old)

        with torch.no_grad():

            cur_valid = self.cluster_valid[node_idxs]
            self.cluster_weights[node_idxs] = torch.where(
                cur_valid,
                self.cluster_weights[node_idxs] * self.cluster_decay,
                self.cluster_weights[node_idxs],
            )

            self.centroids[node_idxs, target_idx] = updated

            old_w = self.cluster_weights[node_idxs, target_idx]
            new_w = torch.where(match, old_w + 1.0, torch.ones_like(old_w))
            self.cluster_weights[node_idxs, target_idx] = new_w

            self.cluster_valid[node_idxs, target_idx] = True

            self.node_step[node_idxs] += 1
            cur_step = self.node_step[node_idxs]
            self.cluster_step[node_idxs, target_idx] = cur_step

    def _nearest_cluster(
        self,
        node_idxs: Tensor,
        values: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:

        valid = self.cluster_valid[node_idxs]
        has_valid = valid.any(dim=1)
        if not has_valid.any():
            zeros = torch.zeros(
                node_idxs.size(0), dtype=torch.long, device=node_idxs.device
            )
            inf = torch.full(
                (node_idxs.size(0),), float("inf"), device=node_idxs.device
            )
            return zeros, inf, has_valid

        v = F.normalize(values, p=2, dim=1).unsqueeze(1)
        c = F.normalize(self.centroids[node_idxs], p=2, dim=2)
        sim = (v * c).sum(dim=2).masked_fill(~valid, float("-inf"))
        best_sim, best_idx = sim.max(dim=1)
        distance = 1.0 - best_sim
        distance = torch.where(
            has_valid, distance, torch.full_like(distance, float("inf"))
        )
        return best_idx, distance, has_valid

    def _replacement_index(self, node_idxs: Tensor) -> Tensor:

        valid = self.cluster_valid[node_idxs]
        has_empty = (~valid).any(dim=1)
        empty_idx = (~valid).float().argmax(dim=1)

        if self.replace_policy == "oldest":
            scores = (
                self.cluster_step[node_idxs].float().masked_fill(~valid, float("inf"))
            )
        elif self.replace_policy == "lightest":
            scores = self.cluster_weights[node_idxs].masked_fill(~valid, float("inf"))
        elif self.replace_policy == "oldest_or_lightest":
            w = self.cluster_weights[node_idxs].float()
            s = self.cluster_step[node_idxs].float()
            latest_s = (
                s.masked_fill(~valid, 0.0).max(dim=1, keepdim=True).values.clamp_min(1)
            )
            w_norm = w / w.masked_fill(~valid, 1.0).max(
                dim=1, keepdim=True
            ).values.clamp_min(0.01)
            s_norm = 1.0 - (s / latest_s.clamp_min(1))
            scores = (w_norm + s_norm).masked_fill(~valid, float("inf"))
        else:
            raise ValueError(f"Unsupported replace_policy: {self.replace_policy}")

        replace_idx = scores.argmin(dim=1)
        return torch.where(has_empty, empty_idx, replace_idx)

    def _attention(self, node_idxs: Tensor, query: Tensor) -> Tensor:

        valid = self.cluster_valid[node_idxs]
        if not valid.any():
            return self.centroids.new_zeros(node_idxs.size(0), self.history_dimension)

        centers = self.centroids[node_idxs]
        Q = self.query_proj(query)
        K = self.key_proj(centers)
        scores = torch.einsum("bd,bcd->bc", Q, K) / self._attn_scale

        w_bias = torch.log1p(self.cluster_weights[node_idxs])
        scores = scores + w_bias.masked_fill(~valid, 0.0)
        scores = scores.masked_fill(~valid, float("-inf"))

        has_valid = valid.any(dim=1)
        scores = torch.where(has_valid.unsqueeze(1), scores, torch.zeros_like(scores))
        attn = F.softmax(scores, dim=1).masked_fill(~valid, 0.0)
        pooled = (centers * attn.unsqueeze(-1)).sum(dim=1)
        return torch.where(has_valid.unsqueeze(1), pooled, torch.zeros_like(pooled))
