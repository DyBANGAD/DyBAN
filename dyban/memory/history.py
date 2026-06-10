from collections import deque

import torch
from torch import nn
from torch_geometric.nn import Linear


class History(nn.Module):
    def __init__(
        self,
        num_nodes,
        num_timeslots,
        dimension,
        device="cpu",
        history_retrieve="last",
        history_decay_beta=0.5,
        history_last_weight=0.5,
        recurrent="gru",
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.history_dimension = dimension
        self.num_timeslots = num_timeslots
        self.history_retrieve = history_retrieve
        self.history_decay_beta = history_decay_beta
        self.history_last_weight = history_last_weight
        self.recurrent = recurrent
        self.device = device

        if recurrent == "rnn":
            self.recurrent_network = nn.RNNCell(
                input_size=dimension, hidden_size=dimension
            )
        elif recurrent == "gru":
            self.recurrent_network = nn.GRUCell(
                input_size=dimension, hidden_size=dimension
            )
        elif recurrent == "lstm":
            self.recurrent_network = nn.LSTMCell(
                input_size=dimension, hidden_size=dimension
            )
        elif recurrent == "none":
            self.recurrent_network = None
        else:
            raise ValueError(f"Unsupported recurrent type: {recurrent}")

        self.history = deque(maxlen=num_timeslots)
        for _ in range(num_timeslots):
            self.history.append(
                torch.zeros(num_nodes, dimension, requires_grad=False).to(device)
            )
        self.register_buffer("last_update", torch.zeros(num_nodes, dtype=torch.float))
        self.register_buffer(
            "last_update_valid", torch.zeros(num_nodes, dtype=torch.bool)
        )

        self.lin = nn.Sequential(
            Linear(-1, dimension),
            nn.ELU(),
            Linear(dimension, dimension),
        )

    def get_history(self, node_idxs, retrieve_gate=None, **kwargs):
        last_mem = self.history[-1][node_idxs]
        hist = torch.stack([m[node_idxs] for m in self.history], dim=0)
        mean_mem = hist.mean(dim=0)
        decay_weights = torch.exp(
            -self.history_decay_beta
            * torch.arange(
                hist.size(0) - 1, -1, -1, device=hist.device, dtype=hist.dtype
            )
        )
        decay_weights = decay_weights / decay_weights.sum()
        decay_mem = (hist * decay_weights.view(-1, 1, 1)).sum(dim=0)
        if retrieve_gate is not None:
            if retrieve_gate.dim() == 1:
                retrieve_gate = retrieve_gate.unsqueeze(1)
            retrieve_gate = retrieve_gate.clamp(0.0, 1.0)
            return retrieve_gate * mean_mem + (1.0 - retrieve_gate) * last_mem
        if self.history_retrieve == "last":
            return last_mem
        if self.history_retrieve == "mean":
            return mean_mem
        if self.history_retrieve == "hybrid":
            return (
                self.history_last_weight * last_mem
                + (1.0 - self.history_last_weight) * mean_mem
            )
        if self.history_retrieve == "decay":
            return decay_mem
        raise ValueError(f"Unsupported history retrieve mode: {self.history_retrieve}")

    def get_last_update(self, node_idxs):
        timestamps = self.last_update[node_idxs]
        valid = self.last_update_valid[node_idxs]
        return timestamps, valid

    def set_history(self, node_idxs, values, timestamps=None):
        for i in range(len(self.history) - 1):
            self.history[i][node_idxs] = self.history[i + 1][node_idxs]
        self.history[-1][node_idxs] = values.data
        if timestamps is not None:
            timestamps = timestamps.to(self.last_update.dtype)
            self.last_update[node_idxs] = timestamps
            self.last_update_valid[node_idxs] = True

    def forward(
        self,
        x,
        idx,
        update=True,
        update_gate=None,
        retrieve_gate=None,
        residual_strength=0.5,
        timestamps=None,
        **kwargs,
    ):
        x = self.lin(x)
        mem = self.get_history(idx, retrieve_gate=retrieve_gate)

        if self.recurrent == "none":
            out = x
        elif self.recurrent == "lstm":
            out = self.recurrent_network(x, (mem, torch.zeros_like(mem)))[0]
        else:
            out = self.recurrent_network(x, mem)

        candidate = out
        if update_gate is not None:
            if update_gate.dim() == 1:
                update_gate = update_gate.unsqueeze(1)
            update_gate = update_gate.clamp(0.0, 1.0)
            scale = (update_gate - 0.5) * 2.0
            out = candidate + residual_strength * scale * (candidate - mem)

        if update:
            self.set_history(idx, out, timestamps=timestamps)
        return out, mem
