from collections import deque
from typing import Optional

import torch
from torch import Tensor, nn


class RawEventBuffer(nn.Module):

    def __init__(
        self,
        num_nodes: int,
        buffer_size: int = 32,
        edge_feat_dim: int = 1,
        struct_feat_dim: int = 0,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.buffer_size = buffer_size
        self.edge_feat_dim = edge_feat_dim
        self.struct_feat_dim = struct_feat_dim

        self.timestamps = deque(maxlen=buffer_size)
        self.partner_ids = deque(maxlen=buffer_size)
        self.edge_feats = deque(maxlen=buffer_size)
        self.struct_feats = deque(maxlen=buffer_size)
        self.roles = deque(maxlen=buffer_size)

        for _ in range(buffer_size):
            self.timestamps.append(torch.zeros(num_nodes, device=device))
            self.partner_ids.append(
                torch.zeros(num_nodes, dtype=torch.long, device=device)
            )
            self.edge_feats.append(torch.zeros(num_nodes, edge_feat_dim, device=device))
            if struct_feat_dim > 0:
                self.struct_feats.append(
                    torch.zeros(num_nodes, struct_feat_dim, device=device)
                )
            self.roles.append(torch.zeros(num_nodes, 2, device=device))

        self.register_buffer(
            "event_count", torch.zeros(num_nodes, dtype=torch.long, device=device)
        )

    def push(
        self,
        node_ids: Tensor,
        timestamps: Tensor,
        partner_ids: Tensor,
        edge_feats: Tensor,
        roles: Tensor,
        struct_feats: Optional[Tensor] = None,
    ):

        ts_slot = torch.zeros(self.num_nodes, device=timestamps.device)
        ts_slot[node_ids] = timestamps.float()
        self.timestamps.append(ts_slot)

        pid_slot = torch.zeros(
            self.num_nodes, dtype=torch.long, device=partner_ids.device
        )
        pid_slot[node_ids] = partner_ids.long()
        self.partner_ids.append(pid_slot)

        ef_slot = torch.zeros(
            self.num_nodes, self.edge_feat_dim, device=edge_feats.device
        )
        ef_slot[node_ids] = edge_feats.float()
        self.edge_feats.append(ef_slot)

        if self.struct_feat_dim > 0:
            if struct_feats is None:
                struct_feats = torch.zeros(
                    node_ids.size(0), self.struct_feat_dim, device=edge_feats.device
                )
            sf_slot = torch.zeros(
                self.num_nodes, self.struct_feat_dim, device=struct_feats.device
            )
            sf_slot[node_ids] = struct_feats.float()
            self.struct_feats.append(sf_slot)

        role_slot = torch.zeros(self.num_nodes, 2, device=roles.device)
        role_slot[node_ids] = roles.float()
        self.roles.append(role_slot)

        self.event_count[node_ids] += 1

    def get_raw_sequence(self, node_ids: Tensor):

        B = node_ids.size(0)
        K = self.buffer_size

        node_ids_cpu = node_ids.to(self.event_count.device)

        ts = torch.stack([slot[node_ids] for slot in self.timestamps], dim=1)
        pids = torch.stack([slot[node_ids] for slot in self.partner_ids], dim=1)
        ef = torch.stack([slot[node_ids] for slot in self.edge_feats], dim=1)
        sf = (
            torch.stack([slot[node_ids] for slot in self.struct_feats], dim=1)
            if self.struct_feat_dim > 0
            else None
        )
        roles = torch.stack([slot[node_ids] for slot in self.roles], dim=1)

        counts = self.event_count[node_ids_cpu].to(ts.device)
        pos_idx = torch.arange(K, device=ts.device).view(1, K)
        valid_mask = pos_idx >= (K - counts.clamp(max=K)).view(B, 1)

        return ts, pids, ef, sf, roles, valid_mask
