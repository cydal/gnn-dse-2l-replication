"""HARP implementation (GUIDANCE.md 2026-12-14 item 2), piece 3:
architecture, replicated from repos/HARP/src/model.py's `Net` class
and repos/HARP/src/nn_att.py's `MyGlobalAttention`, matching the
reported `pragma_as_MLP` / `extended-pseudo-block-connected-hierarchy`
config's own default hyperparameters (read directly from
repos/HARP/src/config.py, not guessed): `num_layers=6`,
`gnn_layer_after_MLP=1` (so 6 conv_layers total: 5 used before the NPT
step, 1 after), `D=64` hidden dim, `gnn_type='transformer'` (same
TransformerConv we already use elsewhere), `jkn_mode='max'`,
`dropout=0.1`, `activation='elu'`, `pragma_order='parallel_and_merge'`,
`separate_T=False` (only P -- program -- pooling is used as the final
graph embedding in this specific config; pragma info reaches P only
indirectly, via the NPT-transformed pseudo-block embeddings' influence
through message passing, not via a separately-pooled T embedding
concatenated in).

GlobalAttentionWithMask replicates `MyGlobalAttention` exactly
(including its specific masking order: the attention gate is softmax-
normalized over ALL nodes in the graph FIRST, THEN the pooled node
features are zeroed for masked-out nodes -- not "restrict attention to
only the unmasked nodes" -- this is what HARP's own code actually does,
not a simplification). Uses torch_geometric.utils.scatter instead of
torch_scatter (unavailable in this env, not used by anything else in
this project) -- scatter(..., reduce='sum') is the same operation
scatter_add performs.
"""
import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, JumpingKnowledge
from torch_geometric.utils import softmax, scatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import MLP  # noqa: E402

D = 64
NUM_LAYERS = 6  # FLAGS.num_layers
GNN_LAYER_AFTER_MLP = 1  # FLAGS.gnn_layer_after_MLP
DROPOUT = 0.1
PRAGMA_TYPES = ["tile", "pipeline", "parallel"]
PRAGMA_VECTOR_SLICE = {"tile": (0, 1), "pipeline": (1, 2), "parallel": (2, 4)}  # [idx_start, idx_end) into the 4-dim vector


class GlobalAttentionWithMask(nn.Module):
    """Exact replica of repos/HARP/src/nn_att.py's MyGlobalAttention."""

    def __init__(self, gate_nn):
        super().__init__()
        self.gate_nn = gate_nn

    def forward(self, x, batch, mask=None):
        gate = self.gate_nn(x).view(-1, 1)
        size = int(batch.max().item()) + 1
        gate = softmax(gate, batch, num_nodes=size)
        if mask is not None:
            x = x * mask.view(-1, 1)
        out = scatter(gate * x, batch, dim=0, dim_size=size, reduce="sum")
        return out


class NPT(nn.Module):
    """Neural Pragma Transformer: a small per-pragma-type MLP, applied
    at pseudo-block nodes with >=1 pragma neighbor (scope_mask==1),
    taking [node_embedding, this pragma type's own slice of the 4-dim
    pragma vector] -> new embedding; the three per-type outputs are
    combined via a merge MLP (pragma_order='parallel_and_merge', the
    reported config's own default -- NOT the 'sequential' alternative
    HARP's code also supports)."""

    def __init__(self, hidden=D):
        super().__init__()
        self.mlps = nn.ModuleDict()
        for ptype in PRAGMA_TYPES:
            start, end = PRAGMA_VECTOR_SLICE[ptype]
            in_dim = hidden + (end - start)
            self.mlps[ptype] = MLP(dims=[in_dim, in_dim // 2, hidden])
        self.merge = MLP(dims=[hidden * len(PRAGMA_TYPES), (hidden * len(PRAGMA_TYPES)) // 2, hidden])

    def forward(self, h, scope_mask, pragma_vec):
        """h: (N, hidden). scope_mask: (N,). pragma_vec: (N, 4)."""
        mask = scope_mask.view(-1, 1)
        per_type_outs = []
        for ptype in PRAGMA_TYPES:
            start, end = PRAGMA_VECTOR_SLICE[ptype]
            mlp_in = torch.cat([h, pragma_vec[:, start:end]], dim=1)
            per_type_outs.append(self.mlps[ptype](mlp_in))
        merged_in = torch.cat(per_type_outs, dim=1)
        merged = self.merge(merged_in)
        # scope nodes get the NPT-transformed embedding, everything else keeps h unchanged
        return h * (1 - mask) + merged * mask


class HARPNet(nn.Module):
    def __init__(self, in_dim, edge_dim, targets, hidden=D, num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.targets = targets
        self.dropout = dropout
        self.conv_first = TransformerConv(in_dim, hidden, heads=1, edge_dim=edge_dim, dropout=dropout)
        total_conv_layers = num_layers - 1 + GNN_LAYER_AFTER_MLP  # 6 TransformerConv layers after conv_first
        self.num_conv_layers_before_npt = num_layers - 1  # 5 used before NPT
        self.conv_layers = nn.ModuleList(
            TransformerConv(hidden, hidden, heads=1, edge_dim=edge_dim, dropout=dropout)
            for _ in range(total_conv_layers)
        )
        self.jkn = JumpingKnowledge("max")
        self.npt = NPT(hidden=hidden)
        gate_nn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.glob_P = GlobalAttentionWithMask(gate_nn)
        hidden_channels = [hidden // 2, hidden // 4, hidden // 8] if hidden <= 64 else [
            hidden // 2, hidden // 4, hidden // 8, hidden // 16, hidden // 32,
        ]
        mlp_dims = [hidden] + hidden_channels + [1]
        self.mlps = nn.ModuleDict({t: MLP(dims=mlp_dims) for t in targets})

    def forward(self, x, edge_index, edge_attr, batch, context_mask, scope_mask, pragma_vec):
        h = F.elu(self.conv_first(x, edge_index, edge_attr=edge_attr))
        layer_outs = [h]
        for i in range(self.num_conv_layers_before_npt):
            h = F.elu(self.conv_layers[i](h, edge_index, edge_attr=edge_attr))
            layer_outs.append(h)

        h = self.npt(h, scope_mask, pragma_vec)

        for conv in self.conv_layers[self.num_conv_layers_before_npt:]:
            h = F.elu(conv(h, edge_index, edge_attr=edge_attr))
            layer_outs.append(h)

        h = self.jkn(layer_outs)
        g = self.glob_P(h, batch, mask=context_mask)
        out = {t: self.mlps[t](g).squeeze(-1) for t in self.targets}
        return out
