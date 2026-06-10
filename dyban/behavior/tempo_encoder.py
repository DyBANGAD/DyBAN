from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..encoder.time_encoder import TimeEncoder


class CausalTransformerEncoder(nn.Module):

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, seq: Tensor, src_key_padding_mask: Tensor = None) -> Tensor:

        K = seq.size(1)
        mask = torch.triu(
            torch.ones(K, K, device=seq.device, dtype=torch.bool), diagonal=1
        )
        return self.transformer(
            seq,
            mask=mask,
            is_causal=True,
            src_key_padding_mask=src_key_padding_mask,
        )


class TokenConstructor(nn.Module):

    def __init__(
        self,
        num_nodes: int,
        d_model: int = 64,
        time_dim: int = 64,
        edge_feat_dim: int = 1,
        struct_feat_dim: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.struct_feat_dim = struct_feat_dim

        self.time_encoder = TimeEncoder(dimension=time_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.partner_embed = nn.Embedding(num_nodes, d_model)

        self.edge_encoder = nn.Linear(edge_feat_dim, d_model)
        self.edge_proj = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        if struct_feat_dim > 0:
            self.struct_encoder = nn.Linear(struct_feat_dim, d_model)
            self.struct_proj = nn.Sequential(
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.struct_encoder = None
            self.struct_proj = None

        self.role_marker = nn.Parameter(torch.zeros(2, d_model))
        nn.init.normal_(self.role_marker, std=0.02)

        num_parts = 5 if struct_feat_dim > 0 else 4
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_model * num_parts),
            nn.Linear(d_model * num_parts, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        timestamps: Tensor,
        partner_ids: Tensor,
        edge_feats: Tensor,
        struct_feats: Optional[Tensor],
        roles: Tensor,
    ) -> Tensor:

        B, K = timestamps.shape

        dt = timestamps.clone()
        dt[:, 1:] = timestamps[:, 1:] - timestamps[:, :-1]
        dt[:, 0] = 0.0

        t_flat = dt.reshape(-1, 1)
        time_enc = self.time_encoder(t_flat)
        time_emb = self.time_proj(time_enc)

        partner_flat = partner_ids.reshape(-1)
        partner_emb = self.partner_embed(partner_flat)

        edge_flat = edge_feats.reshape(-1, edge_feats.size(-1))
        edge_enc = self.edge_encoder(edge_flat)
        edge_emb = self.edge_proj(edge_enc)

        parts = [time_emb, partner_emb, edge_emb]
        if self.struct_encoder is not None:
            if struct_feats is None:
                struct_feats = edge_feats.new_zeros(B, K, self.struct_feat_dim)
            struct_flat = struct_feats.reshape(-1, struct_feats.size(-1))
            struct_enc = self.struct_encoder(struct_flat)
            struct_emb = self.struct_proj(struct_enc)
            parts.append(struct_emb)

        roles_flat = roles.reshape(-1, 2)
        role_emb = roles_flat @ self.role_marker
        parts.append(role_emb)

        token = self.fuse(torch.cat(parts, dim=-1))

        return token.reshape(B, K, -1)


class TEMPOEncoder(nn.Module):

    def __init__(
        self,
        num_nodes: int,
        behavior_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        edge_feat_dim: int = 1,
        struct_feat_dim: int = 0,
    ):
        super().__init__()
        self.behavior_dim = behavior_dim
        self.d_model = d_model

        self.token_constructor = TokenConstructor(
            num_nodes=num_nodes,
            d_model=d_model,
            time_dim=d_model,
            edge_feat_dim=edge_feat_dim,
            struct_feat_dim=struct_feat_dim,
            dropout=dropout,
        )

        self.pos_embed = nn.Parameter(torch.zeros(1, 512, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.encoder = CausalTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.struct_query_proj = (
            nn.Sequential(
                nn.Linear(struct_feat_dim, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            if struct_feat_dim > 0
            else None
        )

        self.ta_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

        self.lm_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

        self.out_proj = nn.Sequential(
            nn.Linear(d_model, behavior_dim),
            nn.LayerNorm(behavior_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.null_embedding = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.null_embedding, std=0.02)

        self._scale = d_model**0.5

    def forward(
        self,
        timestamps: Tensor,
        partner_ids: Tensor,
        edge_feats: Tensor,
        struct_feats: Optional[Tensor],
        roles: Tensor,
        valid_mask: Tensor,
        dst_ids: Tensor = None,
        current_struct_feat: Optional[Tensor] = None,
    ) -> Tensor:

        B, K, _ = roles.shape

        all_invalid = (~valid_mask).all(dim=1)
        has_history = ~all_invalid

        if not has_history.any():
            return self.out_proj(self.null_embedding.expand(B, -1))

        tokens = self.token_constructor(
            timestamps, partner_ids, edge_feats, struct_feats, roles
        )
        x = tokens + self.pos_embed[:, :K, :]

        padding_mask = ~valid_mask

        if all_invalid.any():
            safe_padding = padding_mask.clone()
            safe_padding[all_invalid, 0] = False
            h_full = self.encoder(x, src_key_padding_mask=safe_padding)
        else:
            h_full = self.encoder(x, src_key_padding_mask=padding_mask)

        if dst_ids is not None:
            query = self.token_constructor.partner_embed(dst_ids)
            if current_struct_feat is not None and self.struct_query_proj is not None:
                query = query + self.struct_query_proj(current_struct_feat)
            scores = torch.bmm(query.unsqueeze(1), h_full.transpose(1, 2)) / self._scale
            scores = scores.masked_fill(padding_mask.unsqueeze(1), float("-inf"))

            if all_invalid.any():
                scores[all_invalid, 0, 0] = 0.0
            attn = F.softmax(scores, dim=-1)
            ctx = torch.bmm(attn, h_full).squeeze(1)

            self_ctx = h_full.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp(
                min=1
            )
            g = self.ta_gate(torch.cat([ctx, self_ctx], dim=-1)).sigmoid()
            pooled = g * ctx + (1.0 - g) * self_ctx
        else:
            h_last = h_full[:, -1, :]
            h_mean = h_full.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp(
                min=1
            )
            g = self.lm_gate(torch.cat([h_last, h_mean], dim=-1)).sigmoid()
            pooled = g * h_last + (1.0 - g) * h_mean

        result = self.out_proj(pooled)
        if all_invalid.any():
            null_repr = self.out_proj(self.null_embedding.expand(B, -1))
            result = torch.where(all_invalid.view(B, 1), null_repr, result)
        return result
