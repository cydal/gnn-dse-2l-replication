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


class LearnedEmbeddingProjector(nn.Module):
    """Phase 1.5 (GUIDANCE.md 2026-12-11, variant 1): replaces the itype/
    ptype/ftype/btype one-hot blocks with trainable embedding tables,
    random-init, trained end-to-end jointly with the rest of the model --
    no external pretraining. Implemented as bias-free
    `Linear(vocab_size, emb_dim)` layers applied to each field's existing
    one-hot sub-block within the unchanged 158-dim `x` layout (see
    features.py's docstring for the exact column layout this relies on):
    `W @ onehot` selects column `W[:, category_index]`, mathematically
    identical to an `nn.Embedding` lookup (same gradients), so no changes
    to features.py/dataset.py's node-feature construction are needed --
    this is a model-level reinterpretation of the same one-hot input, not
    a different data pipeline. `ntype` is left as one-hot (vocab=4, too
    small to be worth embedding, and not requested by GUIDANCE.md either).

    Embedding dims (documented per GUIDANCE.md's request to justify the
    choice): itype (vocab=82) -> 32, the largest vocab, most room for a
    richer opcode/keyword representation than one-hot allows; btype
    (vocab=56) -> 24, second-largest; ftype (vocab=8) -> 8 and ptype
    (vocab=7) -> 8, both tiny vocabularies with little to gain from
    compression, kept close to their own vocab size."""

    def __init__(
        self, ntype_dim, ptype_dim, itype_dim, ftype_dim, btype_dim,
        itype_emb=32, ftype_emb=8, btype_emb=24, ptype_emb=8,
    ):
        super().__init__()
        self.ntype_dim = ntype_dim
        self.ptype_dim = ptype_dim
        self.itype_dim = itype_dim
        self.ftype_dim = ftype_dim
        self.btype_dim = btype_dim
        self.ptype_proj = nn.Linear(ptype_dim, ptype_emb, bias=False)
        self.itype_proj = nn.Linear(itype_dim, itype_emb, bias=False)
        self.ftype_proj = nn.Linear(ftype_dim, ftype_emb, bias=False)
        self.btype_proj = nn.Linear(btype_dim, btype_emb, bias=False)
        self.out_dim = ntype_dim + ptype_emb + 1 + itype_emb + ftype_emb + btype_emb

    def forward(self, x):
        o0 = self.ntype_dim
        o1 = o0 + self.ptype_dim
        o2 = o1 + 1  # numeric pragma-value slot, passed through unchanged
        o3 = o2 + self.itype_dim
        o4 = o3 + self.ftype_dim
        o5 = o4 + self.btype_dim
        ntype = x[:, :o0]
        ptype = self.ptype_proj(x[:, o0:o1])
        numeric = x[:, o1:o2]
        itype = self.itype_proj(x[:, o2:o3])
        ftype = self.ftype_proj(x[:, o3:o4])
        btype = self.btype_proj(x[:, o4:o5])
        return torch.cat([ntype, ptype, numeric, itype, ftype, btype], dim=-1)


class GNN_DSE_2L_LearnedEmbed(nn.Module):
    """Same architecture as GNN_DSE_2L (conv_first/conv_layers/jkn/glob/
    mlps unchanged), with a LearnedEmbeddingProjector front-end replacing
    the raw one-hot input -- see that class's docstring."""

    def __init__(
        self, ntype_dim, ptype_dim, itype_dim, ftype_dim, btype_dim, edge_dim, targets,
        itype_emb=32, ftype_emb=8, btype_emb=24, ptype_emb=8, num_layers=2, hidden=HIDDEN,
    ):
        super().__init__()
        self.targets = targets
        self.embed = LearnedEmbeddingProjector(
            ntype_dim, ptype_dim, itype_dim, ftype_dim, btype_dim,
            itype_emb=itype_emb, ftype_emb=ftype_emb, btype_emb=btype_emb, ptype_emb=ptype_emb,
        )
        in_dim = self.embed.out_dim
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
        x = self.embed(x)
        h = F.elu(self.conv_first(x, edge_index, edge_attr=edge_attr))
        layer_outs = [h]
        for conv in self.conv_layers:
            h = F.elu(conv(h, edge_index, edge_attr=edge_attr))
            layer_outs.append(h)
        h = self.jkn(layer_outs)
        g = self.glob(h, batch)
        out = {t: self.mlps[t](g).squeeze(-1) for t in self.targets}
        return out
