from typing import Optional

import torch
from torch import Tensor, nn
from torch_geometric.nn import Linear
from torch_geometric.utils import scatter

from .mlp import MLP
from .tgat_conv import TGATConv
from .time_encoder import TimeEncoder


def time_difference(
    edge_time: Tensor,
    edge_index: Tensor,
    num_nodes: Optional[int] = None,
) -> Tensor:

    dst_node = edge_index[0]

    min_t = scatter(
        edge_time.view(-1), dst_node, reduce="min", dim=0, dim_size=num_nodes
    )

    min_t = min_t[dst_node].view(-1, 1)
    delta_t = edge_time.view_as(min_t) - min_t
    return delta_t


class TGAT(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        hidden_channels: int = 256,
        edge_dim: Optional[int] = None,
        heads: int = 1,
        num_layers: int = 2,
        dropout: float = 0.0,
        residual: bool = True,
    ):
        super().__init__()
        self.dropout = dropout

        self.node_encoder = Linear(in_channels, hidden_channels)

        if edge_dim is not None:
            self.edge_encoder = Linear(edge_dim, hidden_channels)
        else:
            self.edge_encoder = None

        time_encoder = TimeEncoder(dimension=hidden_channels)

        self.convs = nn.ModuleList(
            [
                TGATConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    time_encoder=time_encoder,
                    time_dim=hidden_channels,
                    edge_dim=hidden_channels,
                    heads=heads,
                    dropout=dropout,
                    residual=residual,
                )
                for _ in range(num_layers)
            ]
        )

        self.decoder = MLP(
            [hidden_channels, 512, 256, 128, out_channels],
            norm=None,
            dropout=dropout,
        )
        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.decoder.reset_parameters()

    def encode(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_time: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:

        x = self.node_encoder(x)
        if edge_attr is not None and self.edge_encoder is not None:
            edge_attr = self.edge_encoder(edge_attr)

        edge_time = time_difference(
            edge_time, edge_index, num_nodes=x.size(0)
        ).squeeze()
        for conv in self.convs:
            x = conv(x, edge_index, edge_time, edge_attr)
        return x

    def decode(self, src_emb: Tensor, dst_emb: Optional[Tensor] = None) -> Tensor:

        if dst_emb is not None:
            return self.decoder(src_emb * dst_emb)
        return self.decoder(src_emb)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_time: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:

        x = self.encode(x, edge_index, edge_time, edge_attr)
        x = self.decode(x)
        return x


class MultiScaleBehaviorTGAT(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        hidden_channels: int = 256,
        edge_dim: Optional[int] = None,
        behavior_dim: Optional[int] = None,
        heads: int = 1,
        num_layers: int = 2,
        dropout: float = 0.0,
        residual: bool = True,
        gate_scale: float = 0.1,
        attn_bias_scale: float = 0.1,
        pre_mod_scale: float = 0.1,
    ):
        super().__init__()
        if behavior_dim is None:
            raise ValueError("MultiScaleBehaviorTGAT 必须提供 behavior_dim")

        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.gate_scale = gate_scale
        self.attn_bias_scale = attn_bias_scale
        self.pre_mod_scale = pre_mod_scale

        self.node_encoder = Linear(in_channels, hidden_channels)
        if edge_dim is not None:
            self.edge_encoder = Linear(edge_dim, hidden_channels)
        else:
            self.edge_encoder = None

        self.behavior_pre_mod = nn.Sequential(
            Linear(behavior_dim, hidden_channels),
            nn.Tanh(),
        )

        self.layer_behavior_proj = nn.ModuleList(
            [
                nn.Sequential(
                    Linear(behavior_dim, hidden_channels),
                    nn.ReLU(),
                    Linear(hidden_channels, hidden_channels),
                    nn.Tanh(),
                )
                for _ in range(num_layers)
            ]
        )

        self.history_ctx_encoder = nn.Sequential(
            Linear(hidden_channels, hidden_channels),
            nn.Tanh(),
        )

        time_encoder = TimeEncoder(dimension=hidden_channels)
        self.convs = nn.ModuleList(
            [
                TGATConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    time_encoder=time_encoder,
                    time_dim=hidden_channels,
                    edge_dim=hidden_channels,
                    heads=heads,
                    dropout=dropout,
                    residual=residual,
                )
                for _ in range(num_layers)
            ]
        )

        self.decoder = MLP(
            [hidden_channels, 512, 256, 128, out_channels],
            norm=None,
            dropout=dropout,
        )
        self.reset_parameters()

    def reset_parameters(self):

        for conv in self.convs:
            conv.reset_parameters()
        self.decoder.reset_parameters()
        for module in self.behavior_pre_mod:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        for proj in self.layer_behavior_proj:
            for module in proj:
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
        for module in self.history_ctx_encoder:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    @staticmethod
    def _scatter_context(
        root_context: Tensor,
        x: Tensor,
        root_index: Tensor,
    ) -> Tensor:

        hidden = root_context.size(1)
        node_ctx = x.new_zeros(x.size(0), hidden)
        counts = x.new_zeros(x.size(0), 1)
        node_ctx.index_add_(0, root_index, root_context)
        counts.index_add_(0, root_index, x.new_ones(root_index.size(0), 1))
        return node_ctx / counts.clamp_min(1.0)

    def encode(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_time: Tensor,
        edge_attr: Optional[Tensor] = None,
        root_index: Optional[Tensor] = None,
        root_history: Optional[Tensor] = None,
        root_behavior: Optional[Tensor] = None,
    ) -> Tensor:

        if root_index is None or root_behavior is None:
            raise ValueError("MultiScaleBehaviorTGAT 需要 root_index 和 root_behavior")

        x = self.node_encoder(x)
        if edge_attr is not None and self.edge_encoder is not None:
            edge_attr = self.edge_encoder(edge_attr)

        edge_time = time_difference(
            edge_time, edge_index, num_nodes=x.size(0)
        ).squeeze()

        pre_mod = self.behavior_pre_mod(root_behavior)
        x[root_index] = x[root_index] * (1.0 + self.pre_mod_scale * pre_mod)

        ctx_l0 = self.layer_behavior_proj[0](root_behavior)

        if root_history is not None:
            history_ctx = self.history_ctx_encoder(root_history)
            ctx_l0 = torch.tanh(ctx_l0 + history_ctx)

        node_ctx_l0 = self._scatter_context(ctx_l0, x, root_index)

        x = self.convs[0](
            x,
            edge_index,
            edge_time,
            edge_attr,
            node_context=node_ctx_l0,
            context_scale=self.gate_scale,
            context_mode={"value_gate", "attention_bias"},
        )

        for layer_idx in range(1, self.num_layers):
            ctx_l = self.layer_behavior_proj[layer_idx](root_behavior)
            node_ctx_l = self._scatter_context(ctx_l, x, root_index)
            x = self.convs[layer_idx](
                x,
                edge_index,
                edge_time,
                edge_attr,
                node_context=node_ctx_l,
                context_scale=self.attn_bias_scale,
                context_mode={"attention_bias"},
            )

        return x

    def decode(self, src_emb: Tensor, dst_emb: Optional[Tensor] = None) -> Tensor:

        if dst_emb is not None:
            return self.decoder(src_emb * dst_emb)
        return self.decoder(src_emb)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_time: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:

        x = self.encode(x, edge_index, edge_time, edge_attr)
        x = self.decode(x)
        return x
