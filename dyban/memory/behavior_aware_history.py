import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import Linear

from dyban.memory.time_slot_memory import TimeSlotMemory


class BehaviorAwareHistory(nn.Module):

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
        time_bias_lambda: float = 0.1,
        bah_mode: str = "both",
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

        self.memory = TimeSlotMemory(num_timeslots, num_nodes, dimension)

        self.lin = nn.Sequential(
            Linear(-1, dimension),
            nn.ELU(),
            Linear(dimension, dimension),
        )

        self.query_proj = nn.Linear(dimension, dimension)
        self.key_proj = nn.Linear(dimension, dimension)
        self.time_bias_lambda = nn.Parameter(torch.tensor(time_bias_lambda))
        self.alpha_raw = nn.Parameter(torch.tensor(-3.0))

        self._scale = dimension**0.5

        self._use_attention = bah_mode != "update_only"
        self._use_gate = bah_mode != "retrieve_only"

        self.beh_mod = nn.Linear(dimension, dimension)
        nn.init.xavier_uniform_(self.beh_mod.weight)
        nn.init.zeros_(self.beh_mod.bias)

        self._lstm_zero = None

    def _get_slots_ordered(self, node_idxs):
        return self.memory.get_slots_ordered(node_idxs)

    def _get_history_fallback(self, node_idxs, retrieve_gate=None):
        hist = self._get_slots_ordered(node_idxs)
        last_mem = hist[-1]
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
        raise ValueError(f"Unsupported retrieve mode: {self.history_retrieve}")

    def _get_history_attention(self, node_idxs, query_input):

        slots = self._get_slots_ordered(node_idxs)
        K_slots = slots.size(0)

        Q = self.query_proj(query_input)
        K = self.key_proj(slots)
        scores = torch.einsum("bd,kbd->bk", Q, K) / self._scale

        time_dist = torch.arange(
            K_slots - 1, -1, -1, device=slots.device, dtype=torch.float
        )
        time_bias = -self.time_bias_lambda * torch.log1p(time_dist)
        scores = scores + time_bias.view(1, -1)

        attn = F.softmax(scores, dim=-1)
        attn_pool = torch.einsum("bk,kbd->bd", attn, slots)
        mean_pool = slots.mean(dim=0)
        alpha = self.alpha_raw.sigmoid()
        return alpha * attn_pool + (1.0 - alpha) * mean_pool

    def get_history(self, node_idxs, retrieve_gate=None, query_input=None):
        if query_input is not None and self._use_attention:
            return self._get_history_attention(node_idxs, query_input)
        return self._get_history_fallback(node_idxs, retrieve_gate=retrieve_gate)

    def get_last_update(self, node_idxs):
        return self.memory.get_last_update(node_idxs)

    def set_history(self, node_idxs, values, timestamps=None):
        self.memory.write(node_idxs, values)
        self.memory.update_timestamps(node_idxs, timestamps)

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
    ):
        x = self.lin(x)

        if self._use_attention and behavior_repr is not None:
            query = behavior_repr
        elif self._use_attention:
            query = x
        else:
            query = None
        mem = self.get_history(idx, retrieve_gate=retrieve_gate, query_input=query)

        if self.recurrent == "none":
            out = x
        elif self.recurrent == "lstm":
            B = mem.shape[0]
            if self._lstm_zero is None or self._lstm_zero.shape[0] < B:
                self._lstm_zero = torch.zeros(
                    B, self.history_dimension, device=mem.device
                )
            zero_h = self._lstm_zero[:B]
            out = self.recurrent_network(x, (mem, zero_h))[0]
        else:
            out = self.recurrent_network(x, mem)

        cand = out

        if self._use_gate and behavior_repr is not None:
            u = self.gate_mlp(torch.cat([x, behavior_repr], dim=-1)).sigmoid()
            out = u * cand + (1.0 - u) * mem

        if update_gate is not None:
            if update_gate.dim() == 1:
                update_gate = update_gate.unsqueeze(1)
            update_gate = update_gate.clamp(0.0, 1.0)
            scale = (update_gate - 0.5) * 2.0
            out = out + residual_strength * scale * (cand - mem)

        if update:
            self.set_history(idx, out, timestamps=timestamps)
        return out, mem
