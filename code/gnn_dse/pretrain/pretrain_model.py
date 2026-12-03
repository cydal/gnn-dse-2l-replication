"""VICReg-style pretraining model and losses (brief notes/phase1.5-brief.md
section 2.3: one shared encoder used twice -- masked graph and full graph,
no EMA, no stop-gradient; collapse prevented by variance+covariance loss
terms, not architectural asymmetry).

`Encoder` intentionally duplicates `model.GNN_DSE_2L`'s conv_first/
conv_layers/jkn submodule structure *exactly* (same names, same shapes)
rather than importing/refactoring it, specifically so its `state_dict()`
keys line up 1:1 with `GNN_DSE_2L`'s own flat attribute names -- see
`transplant_encoder_weights` below. Refactoring `model.py` to share a
common base class was considered and rejected: it would change
`GNN_DSE_2L`'s state_dict key names, breaking every already-saved Phase 1
checkpoint (`notes/best_model_regression_*.pt`) that loads with the current
flat keys.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, JumpingKnowledge

HIDDEN = 512  # must match model.HIDDEN for weight-transplant shape compatibility
EDGE_CATEGORIES = 5  # no-edge, control, data, loop-carried-dependency, memory-alias


class Encoder(nn.Module):
    def __init__(self, in_dim, edge_dim, num_layers=2, hidden=HIDDEN):
        super().__init__()
        self.conv_first = TransformerConv(in_dim, hidden, heads=1, edge_dim=edge_dim)
        self.conv_layers = nn.ModuleList(
            TransformerConv(hidden, hidden, heads=1, edge_dim=edge_dim)
            for _ in range(num_layers - 1)
        )
        self.jkn = JumpingKnowledge("max")

    def forward(self, x, edge_index, edge_attr):
        h = F.elu(self.conv_first(x, edge_index, edge_attr=edge_attr))
        layer_outs = [h]
        for conv in self.conv_layers:
            h = F.elu(conv(h, edge_index, edge_attr=edge_attr))
            layer_outs.append(h)
        return self.jkn(layer_outs)


class Predictor(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, z):
        return self.net(z)


class EdgeClassifier(nn.Module):
    def __init__(self, hidden=HIDDEN, num_categories=EDGE_CATEGORIES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(),
            nn.Linear(hidden, num_categories),
        )

    def forward(self, h, pair_src, pair_dst):
        feat = torch.cat([h[pair_src], h[pair_dst]], dim=-1)
        return self.net(feat)


class PretrainModel(nn.Module):
    def __init__(self, in_dim, edge_dim, num_layers=2, hidden=HIDDEN):
        super().__init__()
        self.encoder = Encoder(in_dim, edge_dim, num_layers=num_layers, hidden=hidden)
        self.mask_token = nn.Parameter(torch.zeros(in_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.predictor = Predictor(hidden)
        self.edge_classifier = EdgeClassifier(hidden)

    def forward(self, x, edge_index, edge_attr, mask_indices):
        x_masked = x.clone()
        x_masked[mask_indices] = self.mask_token.to(x.dtype)
        z_masked = self.encoder(x_masked, edge_index, edge_attr)
        z_full = self.encoder(x, edge_index, edge_attr)
        return z_masked, z_full


def vicreg_variance_loss(z, gamma=1.0, eps=1e-4):
    std = torch.sqrt(z.var(dim=0, unbiased=True) + eps)
    return F.relu(gamma - std).mean()


def vicreg_covariance_loss(z):
    n, d = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(n - 1, 1)
    off_diag_sq_sum = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    return off_diag_sq_sum / d


def vicreg_loss(z_masked, z_full, pred, mask_indices, inv_weight=25.0, var_weight=25.0, cov_weight=1.0):
    """Returns (total_loss, components_dict). `pred` = predictor(z_masked)
    at `mask_indices`; invariance is only evaluated at those target nodes
    (brief sec 2.3), variance/covariance over all nodes in the batch."""
    target = z_full[mask_indices]
    invariance = F.smooth_l1_loss(pred, target)
    variance = vicreg_variance_loss(z_masked) + vicreg_variance_loss(z_full)
    covariance = vicreg_covariance_loss(z_masked) + vicreg_covariance_loss(z_full)
    total = inv_weight * invariance + var_weight * variance + cov_weight * covariance
    return total, {
        "invariance": invariance.item(),
        "variance": variance.item(),
        "covariance": covariance.item(),
    }


def byol_loss(pred, target):
    """Item 2, notes/GUIDANCE.md 2026-12-06: BYOL-style predictive loss for
    the EMA/stop-gradient confound-isolation variant -- no variance/
    covariance terms, since collapse is prevented by the EMA/stop-gradient
    asymmetry itself rather than an explicit regularizer. `target` must
    already be detached (computed under the EMA target encoder's
    no-grad forward in train.py)."""
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    return (2 - 2 * (pred * target).sum(dim=-1)).mean()


@torch.no_grad()
def ema_update_encoder(target_encoder, online_conv_first, online_conv_layers, momentum):
    """Momentum-updates `target_encoder` (a standalone `Encoder`) towards
    the online `GNN_DSE_2L` model's own conv_first/conv_layers (jkn is
    parameterless, nothing to update there). Called after every optimizer
    step when --joint_ema_weight > 0."""
    for pt, po in zip(target_encoder.conv_first.parameters(), online_conv_first.parameters()):
        pt.data.mul_(momentum).add_(po.data, alpha=1 - momentum)
    for t_conv, o_conv in zip(target_encoder.conv_layers, online_conv_layers):
        for pt, po in zip(t_conv.parameters(), o_conv.parameters()):
            pt.data.mul_(momentum).add_(po.data, alpha=1 - momentum)


def transplant_encoder_weights(gnn_dse_2l_model, pretrained_encoder_state_dict, mode="full"):
    """Loads a pretrained `Encoder`'s state_dict (its conv_first/conv_layers/
    jkn weights) into a `model.GNN_DSE_2L` instance's matching flat
    attributes. Returns the `(missing, unexpected)` keys from
    `load_state_dict` for the caller to sanity-check.

    mode="full": transplant everything (conv_first + conv_layers + jkn).
    Requires the pretrained encoder's node_dim AND edge_dim to exactly
    match this model's (train.py's --encoders_from is how you arrange
    that for HLSyn's own features).

    mode="conv_layers_only": skip conv_first entirely (its node_dim
    generally won't match -- that's the whole reason this mode exists),
    AND skip each conv_layers[i].lin_edge (a `Linear(edge_dim,
    out_channels)` *separate* from the node-feature projections
    lin_key/lin_query/lin_value/lin_skip -- confirmed via
    TransformerConv's own parameter names, not assumed) since edge_dim
    generally won't match either even though conv_layers' node-feature
    projections operate in the fixed hidden=512 space and transplant
    freely regardless of vocab size. Everything else in conv_layers plus
    jkn (parameterless) transplants normally; conv_first and every
    lin_edge train from scratch."""
    if mode == "full":
        return gnn_dse_2l_model.load_state_dict(pretrained_encoder_state_dict, strict=False)
    if mode == "conv_layers_only":
        filtered = {
            k: v for k, v in pretrained_encoder_state_dict.items()
            if k.startswith("conv_layers.") and ".lin_edge." not in k
        }
        return gnn_dse_2l_model.load_state_dict(filtered, strict=False)
    raise ValueError(f"unknown transplant mode: {mode!r}")
