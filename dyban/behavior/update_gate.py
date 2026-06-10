import torch
from torch import nn


class BehaviorUpdateGate(nn.Module):

    def __init__(
        self,
        behavior_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        history_input_dim: int | None = None,
    ):
        super().__init__()
        self.behavior_dim = behavior_dim
        self.use_state_split = behavior_dim >= 6
        self.history_input_dim = history_input_dim or hidden_dim

        if self.use_state_split:
            self.node_state_encoder = nn.Linear(4, hidden_dim)
            self.pair_state_encoder = nn.Linear(2, hidden_dim)
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.state_fusion_norm = nn.LayerNorm(hidden_dim)
            gate_input_dim = hidden_dim
        else:
            gate_input_dim = behavior_dim

        self.net = nn.Sequential(
            nn.Linear(gate_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.behavior_proj = nn.Sequential(
            nn.Linear(gate_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.history_input_dim),
        )

    def _build_state_context(self, behavior_msg: torch.Tensor) -> torch.Tensor:
        node_state = behavior_msg[:, [0, 3, 1, 4]]
        pair_state = behavior_msg[:, [2, 5]]
        node_repr = torch.tanh(self.node_state_encoder(node_state))
        pair_repr = torch.tanh(self.pair_state_encoder(pair_state))
        fusion_gate = torch.sigmoid(
            self.fusion_gate(torch.cat([node_repr, pair_repr], dim=1))
        )
        fused_state = fusion_gate * node_repr + (1 - fusion_gate) * pair_repr
        return torch.tanh(self.state_fusion_norm(fused_state))

    def _gate_input(self, behavior_msg: torch.Tensor) -> torch.Tensor:
        return (
            self._build_state_context(behavior_msg)
            if self.use_state_split
            else behavior_msg
        )

    def encode_behavior(self, behavior_msg: torch.Tensor) -> torch.Tensor:
        gate_input = self._gate_input(behavior_msg)
        return torch.tanh(self.behavior_proj(gate_input))

    def forward(
        self,
        behavior_msg: torch.Tensor,
        return_behavior_repr: bool = False,
    ):
        gate_input = self._gate_input(behavior_msg)
        gate = torch.sigmoid(self.net(gate_input)).view(-1)
        if not return_behavior_repr:
            return gate
        behavior_repr = torch.tanh(self.behavior_proj(gate_input))
        return gate, behavior_repr
