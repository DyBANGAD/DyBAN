import torch
from torch import nn


class TimeSlotMemory(nn.Module):

    def __init__(self, num_timeslots: int, num_nodes: int, dimension: int):
        super().__init__()
        self.K = num_timeslots
        self.N = num_nodes
        self.D = dimension

        self.register_buffer("slots", torch.zeros(num_nodes, num_timeslots, dimension))
        self.register_buffer("node_ptrs", torch.zeros(num_nodes, dtype=torch.long))
        self.register_buffer("last_update", torch.zeros(num_nodes, dtype=torch.float))
        self.register_buffer(
            "last_update_valid", torch.zeros(num_nodes, dtype=torch.bool)
        )

    def get_slots_ordered(self, node_idxs):

        B = node_idxs.shape[0]
        ptrs = self.node_ptrs[node_idxs]
        offsets = torch.arange(self.K, device=ptrs.device).unsqueeze(0)
        indices = (ptrs.unsqueeze(1) + offsets) % self.K
        result = self.slots[node_idxs.unsqueeze(1).expand(-1, self.K), indices]
        return result.permute(1, 0, 2)

    def write(self, node_idxs, values):

        ptrs = self.node_ptrs[node_idxs]
        self.slots[node_idxs, ptrs] = values.detach()
        self.node_ptrs[node_idxs] = (ptrs + 1) % self.K

    def update_timestamps(self, node_idxs, timestamps):
        if timestamps is not None:
            ts = timestamps.float()
            valid = ~torch.isnan(ts)
            self.last_update[node_idxs[valid]] = ts[valid]
            self.last_update_valid[node_idxs] = valid

    def get_last_update(self, node_idxs):
        return self.last_update[node_idxs], self.last_update_valid[node_idxs]
