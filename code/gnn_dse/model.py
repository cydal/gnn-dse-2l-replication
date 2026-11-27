"""GNN-DSE-2L: 2-layer TransformerConv + JumpingKnowledge(max) + node-attention
pooling + per-target MLP heads. Architecture confirmed against the reference
implementation's logged model repr (configs_for_reproducibility/gnn_dse_2L_v1_r.txt):

Net(
  conv_first: TransformerConv(D_in, 512, heads=1)
  conv_layers: [TransformerConv(512, 512, heads=1)]
  jkn: JumpingKnowledge('max')
  glob: GlobalAttention(gate_nn=Linear(512,512)->ReLU->Linear(512,1))
  MLPs[target]: Linear(512,256)->(128)->(64)->(32)->(16)->(1), ELU between layers
)

Per the reference baseline, classification (validity) is a SEPARATE model,
not a joint head on the regression net -- so this module exposes one Net
class used for both tasks (regression with 5 outputs, classification with a
single logit output), trained independently via --task.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, JumpingKnowledge, GlobalAttention

HIDDEN = 512
MLP_DIMS = [512, 256, 128, 64, 32, 16, 1]


class MLP(nn.Module):
    def __init__(self, dims=MLP_DIMS):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )
        self.activation = nn.ELU()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


class GNN_DSE_2L(nn.Module):
    def __init__(self, in_dim, edge_dim, targets, num_layers=2, hidden=HIDDEN):
        super().__init__()
        self.targets = targets
        self.conv_first = TransformerConv(in_dim, hidden, heads=1, edge_dim=edge_dim)
        self.conv_layers = nn.ModuleList(
            TransformerConv(hidden, hidden, heads=1, edge_dim=edge_dim)
            for _ in range(num_layers - 1)
        )
        self.jkn = JumpingKnowledge("max")
        gate_nn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.glob = GlobalAttention(gate_nn)
        self.mlps = nn.ModuleDict({t: MLP() for t in targets})

    def forward(self, x, edge_index, edge_attr, batch):
        h = F.elu(self.conv_first(x, edge_index, edge_attr=edge_attr))
        layer_outs = [h]
        for conv in self.conv_layers:
            h = F.elu(conv(h, edge_index, edge_attr=edge_attr))
            layer_outs.append(h)
        h = self.jkn(layer_outs)
        g = self.glob(h, batch)
        out = {t: self.mlps[t](g).squeeze(-1) for t in self.targets}
        return out
