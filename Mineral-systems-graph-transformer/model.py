"""Define the graph encoders, view attention, Transformer and supervised classifier."""

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class GraphConvLayer(nn.Module):

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = torch.sparse.mm(adj, x)
        return self.linear(x)


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        if num_layers < 1:
            raise ValueError('At least one GCN layer is required.')
        layers = []
        for layer_idx in range(num_layers):
            layers.append(GraphConvLayer(in_dim if layer_idx == 0 else hidden_dim, hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in layers])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        for layer, norm in zip(self.layers, self.norms):
            h = layer(h, adj)
            h = norm(h)
            h = F.gelu(h)
            h = self.dropout(h)
        return h


class ViewAttention(nn.Module):

    def __init__(self, hidden_dim: int):
        super().__init__()
        mid_dim = max(8, hidden_dim // 2)
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.Tanh(),
            nn.Linear(mid_dim, 1, bias=False),
        )

    def forward(self, view_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.scorer(view_embeddings).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        fused = torch.sum(view_embeddings * weights.unsqueeze(-1), dim=1)
        return fused, weights


class GlobalTokenTransformerLayer(nn.Module):

    def __init__(self, hidden_dim: int, heads: int, num_tokens: int, dropout: float):
        super().__init__()
        self.global_tokens = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        self.token_reads_nodes = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.nodes_read_tokens = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm_token_1 = nn.LayerNorm(hidden_dim)
        self.norm_token_2 = nn.LayerNorm(hidden_dim)
        self.norm_node_1 = nn.LayerNorm(hidden_dim)
        self.norm_node_2 = nn.LayerNorm(hidden_dim)
        self.ffn_token = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_node = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nodes = x.unsqueeze(0)
        tokens = self.global_tokens.unsqueeze(0)
        token_update, _ = self.token_reads_nodes(tokens, nodes, nodes, need_weights=False)
        tokens = self.norm_token_1(tokens + self.dropout(token_update))
        tokens = self.norm_token_2(tokens + self.dropout(self.ffn_token(tokens)))
        node_update, _ = self.nodes_read_tokens(nodes, tokens, tokens, need_weights=False)
        nodes = self.norm_node_1(nodes + self.dropout(node_update))
        nodes = self.norm_node_2(nodes + self.dropout(self.ffn_node(nodes)))
        return nodes.squeeze(0)


class GlobalTokenTransformer(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, num_tokens: int, num_layers: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [GlobalTokenTransformerLayer(hidden_dim, heads, num_tokens, dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class FullSelfAttentionTransformer(nn.Module):

    def __init__(self, hidden_dim: int, heads: int, num_layers: int, dropout: float):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x.unsqueeze(0)).squeeze(0)


class MultiSubgraphSSLTransformer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        gcn_layers: int,
        transformer_layers: int,
        transformer_heads: int,
        transformer_mode: str,
        num_global_tokens: int,
        dropout: float,
    ):
        super().__init__()
        self.source_encoder = GCNEncoder(in_dim, hidden_dim, gcn_layers, dropout)
        self.transport_encoder = GCNEncoder(in_dim, hidden_dim, gcn_layers, dropout)
        self.deposition_encoder = GCNEncoder(in_dim, hidden_dim, gcn_layers, dropout)
        self.view_attention = ViewAttention(hidden_dim)
        if transformer_mode == "full":
            self.transformer = FullSelfAttentionTransformer(hidden_dim, transformer_heads, transformer_layers, dropout)
        elif transformer_mode == "global_token":
            self.transformer = GlobalTokenTransformer(
                hidden_dim, transformer_heads, num_global_tokens, transformer_layers, dropout
            )
        else:
            raise ValueError('Unknown Transformer mode.')
        self.reconstruction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(
        self, x: torch.Tensor, adjs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        h_source = self.source_encoder(x, adjs["source"])
        h_transport = self.transport_encoder(x, adjs["transport"])
        h_deposition = self.deposition_encoder(x, adjs["deposition"])
        view_stack = torch.stack([h_source, h_transport, h_deposition], dim=1)
        fused, attn = self.view_attention(view_stack)
        z = self.transformer(fused)
        return z, {"source": h_source, "transport": h_transport, "deposition": h_deposition}, attn

    def forward(
        self, x: torch.Tensor, adjs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        z, views, attn = self.encode(x, adjs)
        recon = self.reconstruction_head(z)
        return recon, z, views, attn


class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SingleSpatialModel(nn.Module):
    def __init__(self, in_dim: int, first_hidden: int, hidden_dim: int = 64):
        super().__init__()
        self.layer1 = GraphConvLayer(in_dim, first_hidden)
        self.layer2 = GraphConvLayer(first_hidden, hidden_dim)
        self.norm1 = nn.LayerNorm(first_hidden)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.transformer = GlobalTokenTransformer(hidden_dim, 4, 64, 1, 0.2)
        self.reconstruction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor, adj: torch.Tensor):
        h = self.dropout(F.gelu(self.norm1(self.layer1(x, adj))))
        h = self.dropout(F.gelu(self.norm2(self.layer2(h, adj))))
        z = self.transformer(h)
        return z, h

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        z, h = self.encode(x, adj)
        return self.reconstruction_head(z), z, h


class MeanAttention(nn.Module):
    def forward(self, view_embeddings):
        return view_embeddings.mean(dim=1), view_embeddings.new_full(view_embeddings.shape[:2], 1.0 / view_embeddings.shape[1])


class LinearBranch(nn.Module):
    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.linear = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, adj):
        return self.dropout(F.gelu(self.norm(self.linear(x))))
