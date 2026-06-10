from typing import List, Optional, Set, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import Linear
from torch_geometric.utils import scatter

from .mlp import MLP


def _resolve_modes(context_mode: Union[str, List[str], Set[str]]) -> Set[str]:
    if isinstance(context_mode, str):
        return {context_mode}
    return set(context_mode)


class TGATConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_encoder: nn.Module,
        time_dim: int,
        context_dim: int = 0,
        edge_dim: Optional[int] = None,
        heads: int = 1,
        dropout: float = 0.0,
        residual: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim = edge_dim or 0
        self.time_dim = time_dim
        self.context_dim = context_dim
        self.time_encoder = time_encoder
        self.heads = heads
        self.residual = residual

        if residual and in_channels != out_channels:
            self.lin_res = Linear(in_channels, out_channels, bias=False)
        else:
            self.lin_res = None

        self.d_k = out_channels // self.heads
        self.scale = self.d_k ** (-0.5)
        self.query_dim = in_channels + time_dim + context_dim
        self.key_dim = in_channels + time_dim + edge_dim + context_dim

        self.q_linears = nn.Sequential(Linear(self.query_dim, out_channels), nn.ReLU())
        self.k_linears = nn.Sequential(Linear(self.key_dim, out_channels), nn.ReLU())
        self.v_linears = Linear(self.key_dim, out_channels)

        self.attn_bias_proj = nn.Sequential(
            Linear(out_channels, out_channels),
            nn.ReLU(),
            Linear(out_channels, heads),
        )

        self.merger = MLP(
            [in_channels + out_channels, in_channels, out_channels],
            norm=None,
            dropout=dropout,
        )

    def reset_parameters(self):
        for lin in self.q_linears:
            if hasattr(lin, "reset_parameters"):
                lin.reset_parameters()
        for lin in self.k_linears:
            if hasattr(lin, "reset_parameters"):
                lin.reset_parameters()
        self.v_linears.reset_parameters()
        for lin in self.attn_bias_proj:
            if hasattr(lin, "reset_parameters"):
                lin.reset_parameters()
        self.merger.reset_parameters()
        if self.lin_res is not None:
            self.lin_res.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_time: Tensor,
        edge_attr: Optional[Tensor],
        node_context: Optional[Tensor] = None,
        context_scale: float = 1.0,
        context_mode: Union[str, List[str], Set[str]] = "concat",
    ) -> Tensor:
        node_i = edge_index[0]
        node_j = edge_index[1]
        x_i = x[node_i]
        x_j = x[node_j]

        src_time = self.time_encoder(x_i.new_zeros(x_i.size(0), 1))
        edge_time = self.time_encoder(edge_time.unsqueeze(1))
        source_node_vec = torch.cat([x_i, src_time], dim=1)
        target_node_vec = torch.cat([x_j, edge_time], dim=1)

        _modes = _resolve_modes(context_mode)

        if node_context is not None and "concat" in _modes:
            root_context = node_context[node_i]
            source_node_vec = torch.cat([source_node_vec, root_context], dim=1)
            target_node_vec = torch.cat([target_node_vec, root_context], dim=1)

        if edge_attr is not None:
            target_node_vec = torch.cat([target_node_vec, edge_attr], dim=1)

        q_mat = torch.reshape(
            self.q_linears(source_node_vec), [-1, self.heads, self.d_k]
        )
        k_mat = torch.reshape(
            self.k_linears(target_node_vec), [-1, self.heads, self.d_k]
        )
        v_mat = torch.reshape(
            self.v_linears(target_node_vec), [-1, self.heads, self.d_k]
        )

        if node_context is not None and "value" in _modes:
            value_context = torch.reshape(
                node_context[node_i], [-1, self.heads, self.d_k]
            )
            v_mat = v_mat + context_scale * value_context
        if node_context is not None and "value_gate" in _modes:
            gate_context = torch.reshape(
                node_context[node_i], [-1, self.heads, self.d_k]
            )
            gate = torch.sigmoid(gate_context)
            v_mat = (1.0 + context_scale * gate) * v_mat

        res_att = torch.sum(q_mat * k_mat, dim=-1) * self.scale

        if node_context is not None and "attention_bias" in _modes:
            bias = self.attn_bias_proj(node_context[node_i])
            res_att = res_att + context_scale * bias

        scores = self.scatter_softmax(res_att, node_i)

        v = torch.unsqueeze(scores, dim=2) * v_mat
        v = torch.reshape(v, [-1, self.out_channels])

        out = scatter(v, node_i, dim=0, dim_size=x.size(0), reduce="sum")
        out = torch.cat([x, out], dim=1)
        out = self.merger(out)

        if self.residual:
            residual = self.lin_res(x) if self.lin_res is not None else x
            out = out + residual
        return out

    def scatter_softmax(self, res_att: Tensor, node_i: Tensor) -> Tensor:
        scores = torch.zeros_like(res_att)
        for head_idx in range(self.heads):
            head_scores = res_att[:, head_idx]
            max_vals = scatter(head_scores, node_i, dim=0, reduce="max")
            head_scores = head_scores - max_vals[node_i]
            head_scores = torch.exp(head_scores)
            sum_vals = scatter(head_scores, node_i, dim=0, reduce="sum")
            scores[:, head_idx] = head_scores / sum_vals[node_i].clamp_min(1e-10)
        return scores

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self.in_channels}, "
            f"{self.out_channels}, heads={self.heads})"
        )
