"""Train and evaluate GNN-DSE-2L on HLSyn SDX (v18), official kernels_inductive
split, replicating configs_for_reproducibility/gnn_dse_2L_v1_{r,c}.txt.

Usage:
  python train.py --task regression --epochs 1000
  python train.py --task classification --epochs 1000
"""
import argparse
import functools
import json
import math
import os
import pickle
import random
import sys
import time

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
from checkpoint_utils import atomic_save
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import REGRESSION_TARGETS, IND_OVERRIDE_TAG, build_dataset, speedup_log2_to_perf
from model import GNN_DSE_2L, HIDDEN
import wandb_utils

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "phase2"))
from delta_pairs_utils import load_train_only_delta_pairs  # noqa: E402

DEFAULT_DELTA_PAIRS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "notes", "pragma_pairs_v18.json")

DATA_ROOT = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "data"
)
DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "cache")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_or_build_dataset(
    task, split_seed, force_regen=False, encoders=None, encoders_tag=None,
    with_pretrain_aux=False, structural_features=False, numeric_normalize=False, typed_edges=False,
    critical_path_feature=False, ii_estimate_feature=False, decoupled_feature=None,
):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag_suffix = f"_{encoders_tag}" if encoders_tag else ""
    aux_suffix = "_pretrainaux" if with_pretrain_aux else ""
    struct_suffix = "_structfeat" if structural_features else ""
    numnorm_suffix = "_numnorm" if numeric_normalize else ""
    typededge_suffix = "_typededge" if typed_edges else ""
    cp_suffix = "_critpath" if critical_path_feature else ""
    ii_suffix = "_iiest" if ii_estimate_feature else ""
    decoupled_suffix = f"_decoupled_{decoupled_feature}" if decoupled_feature else ""
    cache_path = os.path.join(
        CACHE_DIR,
        f"splits_{task}_seed{split_seed}{tag_suffix}{aux_suffix}{struct_suffix}{numnorm_suffix}"
        f"{typededge_suffix}{cp_suffix}{ii_suffix}{decoupled_suffix}{IND_OVERRIDE_TAG}.pkl",
    )
    if os.path.exists(cache_path) and not force_regen:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    built_encoders, graph_assets, splits = build_dataset(
        DESIGNS_DIR, GRAPHS_DIR, task=task, split_seed=split_seed, encoders=encoders,
        with_pretrain_aux=with_pretrain_aux, structural_features=structural_features,
        numeric_normalize=numeric_normalize, typed_edges=typed_edges,
        critical_path_feature=critical_path_feature, ii_estimate_feature=ii_estimate_feature,
        decoupled_feature=decoupled_feature,
    )
    with open(cache_path, "wb") as f:
        pickle.dump((built_encoders, graph_assets, splits), f)
    return built_encoders, graph_assets, splits


def to_loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _model_forward_for_eval_utils(model, batch, device):
    """eval_utils.run_adaptation_protocol's forward_fn signature
    (model, batch, device) -> (out_dict, y) -- for
    GNN_DSE_2L_DecoupledStruct specifically (needs batch.x_struct)."""
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.x_struct)
    return out, batch.y


def _model_forward(model, batch):
    """GUIDANCE.md 2026-12-14 item 1: GNN_DSE_2L_DecoupledStruct needs an
    extra `x_struct` argument (its own decoupled structural-feature
    projection, added to the embedding after conv_first -- see
    model.py) that plain GNN_DSE_2L/GNN_DSE_2L_LearnedEmbed don't take.
    `batch.x_struct` is only present when --decoupled_feature was set at
    dataset-build time (PyG's Batch collation carries it through
    automatically, same as `x`), so this dispatches on its presence
    rather than needing every call site to know which model/dataset
    combination is active."""
    if hasattr(batch, "x_struct"):
        return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.x_struct)
    return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)


def regression_step(model, batch, device, use_amp=False):
    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = _model_forward(model, batch)
        losses = {}
        for i, t in enumerate(REGRESSION_TARGETS):
            pred = out[t]
            target = batch.y[:, i]
            losses[t] = F.mse_loss(pred, target)
        total = sum(losses.values())
    return total, losses, out


def joint_regression_step(model, joint_aux, batch, device, use_amp=False, vicreg_weight=1.0, aux_weight=1.0):
    """Item 3 (notes/GUIDANCE.md 2026-12-05): regression loss (identical to
    regression_step) plus a VICReg self-supervised term computed on the
    SAME batch, no separate pretraining phase/corpus. Reimplements
    GNN_DSE_2L's encoder forward inline (conv_first/conv_layers/jkn)
    rather than modifying model.py, so this stays strictly additive --
    model.forward() and every other call site are untouched. The
    regression prediction uses the unmasked pass's pooled embedding (`g`),
    identical to what model.forward() would have produced."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
    from pretrain_model import vicreg_loss

    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        h_full = F.elu(model.conv_first(batch.x, batch.edge_index, edge_attr=batch.edge_attr))
        layer_outs = [h_full]
        for conv in model.conv_layers:
            h_full = F.elu(conv(h_full, batch.edge_index, edge_attr=batch.edge_attr))
            layer_outs.append(h_full)
        h_full = model.jkn(layer_outs)
        g = model.glob(h_full, batch.batch)
        out = {t: model.mlps[t](g).squeeze(-1) for t in model.targets}

        losses = {t: F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS)}
        regression_loss = sum(losses.values())

        x_masked = batch.x.clone()
        x_masked[batch.mask_indices] = joint_aux.mask_token.to(batch.x.dtype)
        h_masked = F.elu(model.conv_first(x_masked, batch.edge_index, edge_attr=batch.edge_attr))
        layer_outs_m = [h_masked]
        for conv in model.conv_layers:
            h_masked = F.elu(conv(h_masked, batch.edge_index, edge_attr=batch.edge_attr))
            layer_outs_m.append(h_masked)
        h_masked = model.jkn(layer_outs_m)
        pred = joint_aux.predictor(h_masked[batch.mask_indices])

    vicreg_total, components = vicreg_loss(h_masked.float(), h_full.float(), pred.float(), batch.mask_indices)

    aux_loss = torch.tensor(0.0, device=device)
    if batch.pair_src.numel() > 0:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = joint_aux.edge_classifier(h_full, batch.pair_src, batch.pair_dst)
        aux_loss = F.cross_entropy(logits.float(), batch.pair_label)

    total = regression_loss + vicreg_weight * vicreg_total + aux_weight * aux_loss
    return total, losses, out, {"vicreg": vicreg_total.item(), "aux": aux_loss.item(), **components}


def joint_sigreg_step(model, joint_aux, batch, device, use_amp=False, sigreg_weight=1.0, aux_weight=1.0, sigreg_directions=8):
    """Item 3, notes/GUIDANCE.md 2026-12-06 (second confound isolation):
    identical harness to joint_regression_step, swapping vicreg_loss for
    pretrain_model.sigreg_total_loss (same invariance term, SIGReg's
    sketched characteristic-function normality test in place of
    variance+covariance) -- see sigreg_total_loss's docstring."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
    from pretrain_model import sigreg_total_loss

    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        h_full = F.elu(model.conv_first(batch.x, batch.edge_index, edge_attr=batch.edge_attr))
        layer_outs = [h_full]
        for conv in model.conv_layers:
            h_full = F.elu(conv(h_full, batch.edge_index, edge_attr=batch.edge_attr))
            layer_outs.append(h_full)
        h_full = model.jkn(layer_outs)
        g = model.glob(h_full, batch.batch)
        out = {t: model.mlps[t](g).squeeze(-1) for t in model.targets}

        losses = {t: F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS)}
        regression_loss = sum(losses.values())

        x_masked = batch.x.clone()
        x_masked[batch.mask_indices] = joint_aux.mask_token.to(batch.x.dtype)
        h_masked = F.elu(model.conv_first(x_masked, batch.edge_index, edge_attr=batch.edge_attr))
        layer_outs_m = [h_masked]
        for conv in model.conv_layers:
            h_masked = F.elu(conv(h_masked, batch.edge_index, edge_attr=batch.edge_attr))
            layer_outs_m.append(h_masked)
        h_masked = model.jkn(layer_outs_m)
        pred = joint_aux.predictor(h_masked[batch.mask_indices])

    sigreg_total, components = sigreg_total_loss(
        h_masked.float(), h_full.float(), pred.float(), batch.mask_indices,
        sigreg_weight=25.0, num_directions=sigreg_directions,
    )

    aux_loss = torch.tensor(0.0, device=device)
    if batch.pair_src.numel() > 0:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = joint_aux.edge_classifier(h_full, batch.pair_src, batch.pair_dst)
        aux_loss = F.cross_entropy(logits.float(), batch.pair_label)

    total = regression_loss + sigreg_weight * sigreg_total + aux_weight * aux_loss
    return total, losses, out, {"sigreg": sigreg_total.item(), "aux": aux_loss.item(), **components}


def joint_ema_step(model, ema_encoder, joint_aux, batch, device, use_amp=False, ema_weight=1.0, aux_weight=1.0):
    """Item 2, notes/GUIDANCE.md 2026-12-06 (confound isolation): same
    joint-training harness as joint_regression_step (regression loss plus
    an auxiliary typed-edge-classification loss, both on `h_full`), but the
    self-supervised embedding-prediction term swaps VICReg for an EMA
    target encoder + stop-gradient + simple BYOL-style predictive loss --
    isolating whether VICReg's specific mechanism is the confound, versus
    any joint-embedding latent-prediction approach being mismatched to
    this task. `ema_encoder` is a standalone pretrain_model.Encoder kept in
    eval()/no-grad and momentum-updated (see pretrain_model.ema_update_encoder)
    after every optimizer step in the training loop -- it never receives
    gradients directly."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
    from pretrain_model import byol_loss

    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        h_full = F.elu(model.conv_first(batch.x, batch.edge_index, edge_attr=batch.edge_attr))
        layer_outs = [h_full]
        for conv in model.conv_layers:
            h_full = F.elu(conv(h_full, batch.edge_index, edge_attr=batch.edge_attr))
            layer_outs.append(h_full)
        h_full = model.jkn(layer_outs)
        g = model.glob(h_full, batch.batch)
        out = {t: model.mlps[t](g).squeeze(-1) for t in model.targets}

        losses = {t: F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS)}
        regression_loss = sum(losses.values())

        x_masked = batch.x.clone()
        x_masked[batch.mask_indices] = joint_aux.mask_token.to(batch.x.dtype)
        h_masked = F.elu(model.conv_first(x_masked, batch.edge_index, edge_attr=batch.edge_attr))
        layer_outs_m = [h_masked]
        for conv in model.conv_layers:
            h_masked = F.elu(conv(h_masked, batch.edge_index, edge_attr=batch.edge_attr))
            layer_outs_m.append(h_masked)
        h_masked = model.jkn(layer_outs_m)
        pred = joint_aux.predictor(h_masked[batch.mask_indices])

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            h_target = ema_encoder(batch.x, batch.edge_index, batch.edge_attr)
        target = h_target[batch.mask_indices].float()

    byol_total = byol_loss(pred.float(), target)

    aux_loss = torch.tensor(0.0, device=device)
    if batch.pair_src.numel() > 0:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = joint_aux.edge_classifier(h_full, batch.pair_src, batch.pair_dst)
        aux_loss = F.cross_entropy(logits.float(), batch.pair_label)

    total = regression_loss + ema_weight * byol_total + aux_weight * aux_loss
    return total, losses, out, {"byol": byol_total.item(), "aux": aux_loss.item()}


def delta_consistency_loss(model, delta_pairs, train_dataset, device, batch_size, margin, use_amp=False):
    """delta-consistency-training-spec.md: margin-based pairwise loss
    directly penalizing wrong-sign predictions on known (Trans-kernel,
    train-split-only -- see delta_pairs_utils) pragma-edit pairs. Reuses
    train_dataset's own __getitem__ (the exact featurization path
    regression_step's batches go through) for both endpoints, so this
    isn't a second implementation that could silently diverge.

    delta_loss = relu(margin - true_sign * (pred_to - pred_from)),
    averaged over the sampled pairs. true_sign = +1 if true_delta>=0 else -1."""
    sample = random.choices(delta_pairs, k=batch_size) if len(delta_pairs) < batch_size else random.sample(delta_pairs, batch_size)
    from_batch = Batch.from_data_list([train_dataset[p["from_idx"]] for p in sample]).to(device)
    to_batch = Batch.from_data_list([train_dataset[p["to_idx"]] for p in sample]).to(device)
    true_sign = torch.tensor(
        [1.0 if p["true_delta"] >= 0 else -1.0 for p in sample], device=device,
    )
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        pred_from = _model_forward(model, from_batch)["perf"]
        pred_to = _model_forward(model, to_batch)["perf"]
        margin_term = margin - true_sign * (pred_to.float() - pred_from.float())
        loss = F.relu(margin_term).mean()
    return loss


def classification_step(model, batch, device, use_amp=False):
    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = _model_forward(model, batch)
        logits = out["valid"]
        target = batch.y[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits, target)
    return loss, logits, target


@torch.no_grad()
def evaluate_regression(model, loader, device, use_amp=False):
    model.eval()
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    perf_sq_err_raw = 0.0
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = _model_forward(model, batch)
        bsz = batch.y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t].float(), batch.y[:, i], reduction="sum").item()
        perf_pred_raw = speedup_log2_to_perf(out["perf"].float())
        perf_true_raw = batch.raw_perf.squeeze(-1).float()
        perf_sq_err_raw += ((perf_pred_raw - perf_true_raw) ** 2).sum().item()
    rmse = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    rmse["ALL"] = sum(rmse.values())
    rmse["perf_raw_rmse"] = math.sqrt(perf_sq_err_raw / n)
    return rmse


@torch.no_grad()
def evaluate_classification(model, loader, device, use_amp=False):
    model.eval()
    correct, n, tp, fp, fn = 0, 0, 0, 0, 0
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = _model_forward(model, batch)
        pred = (torch.sigmoid(out["valid"].float()) >= 0.5).float()
        target = batch.y[:, 0]
        correct += (pred == target).sum().item()
        tp += ((pred == 1) & (target == 1)).sum().item()
        fp += ((pred == 1) & (target == 0)).sum().item()
        fn += ((pred == 0) & (target == 1)).sum().item()
        n += target.size(0)
    acc = correct / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["regression", "classification"], required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument(
        "--lr_schedule", choices=["cosine", "plateau", "none"], default="cosine",
        help="notes/GUIDANCE.md 2026-12-09 standing rule: every Phase 1.5 run must use "
        "an LR schedule (Phase 1 itself used a fixed LR to match the paper exactly, not "
        "repeated here). 'cosine' (default): cosine decay over --epochs with a short "
        "linear warmup (see --lr_warmup_frac). 'plateau': ReduceLROnPlateau on val "
        "ALL-rmse (see --lr_plateau_patience/--lr_plateau_factor). 'none' only for "
        "faithfully replicating something that itself used a fixed LR (e.g. the HLSyn "
        "adaptation protocol's own mini-epoch fine-tuning, implemented separately in "
        "adapt_hlsyn_protocol.py, not via this flag) -- don't use 'none' for a new "
        "experiment.",
    )
    ap.add_argument(
        "--lr_warmup_frac", type=float, default=0.03,
        help="fraction of --epochs spent in linear warmup before cosine decay begins "
        "(only used when --lr_schedule cosine).",
    )
    ap.add_argument(
        "--lr_plateau_patience", type=int, default=12,
        help="epochs with no val improvement before ReduceLROnPlateau halves the LR "
        "(only used when --lr_schedule plateau).",
    )
    ap.add_argument(
        "--lr_plateau_factor", type=float, default=0.5,
        help="LR multiplier when ReduceLROnPlateau fires (only used when --lr_schedule plateau).",
    )
    ap.add_argument("--force_regen", action="store_true")
    ap.add_argument(
        "--no_amp", action="store_true",
        help="disable automatic mixed precision (fp16 autocast + loss scaling). "
        "On by default on CUDA for faster iteration -- T4 (this box's GPU) has no "
        "bf16 tensor cores, so this uses fp16 + GradScaler, not bf16.",
    )
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--split_seed", type=int, default=123, help="seed for the kernels_inductive train/val/trans_test split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None, help="path to periodic checkpoint .pt file")
    ap.add_argument("--checkpoint_every", type=int, default=5)
    ap.add_argument("--resume", action="store_true", help="deprecated, no-op: resuming is now automatic whenever a checkpoint exists")
    ap.add_argument("--no_wandb", action="store_true", help="disable wandb logging (2026-12-08: on by default)")
    ap.add_argument(
        "--run_tag", default=None,
        help="appended to the saved best-model filename (best_model_{task}_seed{split_seed}"
        "[_{run_tag}]_{label}.pt) so runs that share task+split_seed (e.g. a baseline run "
        "and a --pretrained_encoder comparison run) don't silently overwrite each other's "
        "saved weights in notes/. Leave unset to reproduce the exact Phase 1 filenames.",
    )
    ap.add_argument(
        "--pretrained_encoder", default=None,
        help="path to a Phase 1.5 pretrain_train.py output (.pt with an 'encoder_state' "
        "key) to warm-start the TransformerConv+JKN encoder layers from. Only the "
        "encoder transplants; pooling/MLP heads still train from scratch.",
    )
    ap.add_argument(
        "--init_from_checkpoint", default=None,
        help="item 1, notes/GUIDANCE.md 2026-12-06: path to a FULL GNN_DSE_2L "
        "checkpoint (.pt with a 'model_state' key covering encoder AND regression "
        "heads, e.g. pretrain_supervised_harp.py's --out) to initialize every weight "
        "from -- the standard transfer-learning recipe (pretrain whole model on a "
        "related labeled task, fine-tune on the target task), unlike "
        "--pretrained_encoder which only ever warm-starts the encoder. Requires exact "
        "node_dim/edge_dim match (no --encoders_from support needed here since this "
        "script's pretraining counterpart already featurizes through HLSyn's own "
        "fitted encoders). Loads weights only -- not a --resume, no optimizer/epoch "
        "state carried over, fine-tuning starts at epoch 0 with a fresh optimizer.",
    )
    ap.add_argument(
        "--transplant_mode", choices=["full", "conv_layers_only"], default="conv_layers_only",
        help="with --pretrained_encoder: 'conv_layers_only' (default) transplants only "
        "conv_layers/jkn (the fixed 512-dim hidden-space part, unaffected by input vocab "
        "size) and trains conv_first from scratch on HLSyn's own native features -- safe "
        "whenever the pretraining corpus used a different vocabulary/node_dim than HLSyn's. "
        "'full' also transplants conv_first, which requires --encoders_from pointing at the "
        "SAME vocabulary the pretraining run used (dimensions must match exactly).",
    )
    ap.add_argument(
        "--encoders_from", default=None,
        help="path to a pickled GraphEncoders (e.g. Phase 1.5's "
        "pretrain_vocab_encoders.pkl) to featurize HLSyn through instead of fitting a "
        "fresh vocabulary on HLSyn's own graphs. Only meaningful with "
        "--transplant_mode full.",
    )
    ap.add_argument(
        "--select_by", choices=["val", "ind"], default="val",
        help="metric that drives early stopping and the primary saved checkpoint. "
        "'val' (default) matches the paper's own protocol and is what Phase 1's "
        "replication-gate numbers used. 'ind' selects/stops on held-out-kernel "
        "generalization instead -- tried and reverted: Ind RMSE is noisy (6 kernels, "
        "~1.5k examples) and has no real trend over training, so patience logic just "
        "locks onto an early lucky draw (observed epoch 3 and 25 'best' checkpoints "
        "with much worse Trans RMSE for no real Ind gain). Both best_val_state and "
        "best_ind_state are tracked and reported regardless of which drives stopping, "
        "so the Ind-vs-epoch curve is still visible in the logs either way.",
    )
    ap.add_argument(
        "--joint_vicreg_weight", type=float, default=0.0,
        help="item 3, notes/GUIDANCE.md 2026-12-05: train the VICReg self-supervised "
        "loss jointly with the regression loss, directly on HLSyn's own labeled data "
        "(no separate pretraining phase/corpus). 0.0 (default) disables this entirely, "
        "reproducing the exact Phase 1 training loop. Weight for the VICReg term "
        "(invariance+variance+covariance, which already has 25:25:1 internal "
        "weighting -- see pretrain_model.vicreg_loss -- so its raw magnitude is "
        "~20-45, vs. the primary regression loss's ~5-7; pass a small value like "
        "0.1-0.2 here, not 1.0, to keep it from dominating as intended) added to "
        "the primary regression loss; only supported for --task regression.",
    )
    ap.add_argument(
        "--joint_aux_weight", type=float, default=1.0,
        help="weight for the auxiliary typed-edge-classification loss within the "
        "joint objective (only used when --joint_vicreg_weight > 0).",
    )
    ap.add_argument(
        "--joint_ema_weight", type=float, default=0.0,
        help="item 2, notes/GUIDANCE.md 2026-12-06 (confound isolation): same joint "
        "harness as --joint_vicreg_weight, but swaps the VICReg objective for an "
        "EMA target encoder + stop-gradient + simple BYOL-style predictive loss "
        "(no variance/covariance terms -- collapse is prevented by the EMA/"
        "stop-gradient asymmetry itself). 0.0 (default) disables this entirely. "
        "Mutually exclusive with --joint_vicreg_weight. Only supported for "
        "--task regression.",
    )
    ap.add_argument(
        "--ema_momentum", type=float, default=0.99,
        help="momentum for the EMA target encoder update (only used when "
        "--joint_ema_weight > 0); target = momentum*target + (1-momentum)*online, "
        "applied after every optimizer step.",
    )
    ap.add_argument(
        "--joint_sigreg_weight", type=float, default=0.0,
        help="item 3, notes/GUIDANCE.md 2026-12-06 (second confound isolation, lowest "
        "priority of the four items): same joint harness as --joint_vicreg_weight, but "
        "swaps VICReg's variance+covariance regularizer for SIGReg's sketched "
        "characteristic-function normality test (see pretrain_model.sigreg_total_loss). "
        "0.0 (default) disables this entirely. Mutually exclusive with "
        "--joint_vicreg_weight/--joint_ema_weight. Only supported for --task regression.",
    )
    ap.add_argument(
        "--sigreg_directions", type=int, default=8,
        help="number of random hyperspherical directions to sketch the "
        "characteristic-function test over (only used when --joint_sigreg_weight > 0).",
    )
    ap.add_argument(
        "--structural_features", action="store_true",
        help="item 4, notes/GUIDANCE.md 2026-12-06: append 3 explicit structural "
        "scalars (loop-nesting depth, on-dependency-cycle flag, distance to loop "
        "header) to every node's feature vector -- see structural_features.py. "
        "No pretraining/transplant involved; testable directly on the from-scratch "
        "baseline. Off by default, zero effect on existing runs.",
    )
    ap.add_argument(
        "--numeric_normalize", action="store_true",
        help="Phase 1.5 variant 2, notes/GUIDANCE.md 2026-12-11: z-score normalize "
        "the raw numeric pragma-value feature slot (fit on train split only, applied "
        "uniformly -- see dataset.fit_numeric_normalizer), instead of leaving it raw/"
        "unnormalized next to the one-hot/embedding blocks. Off by default.",
    )
    ap.add_argument(
        "--learned_embeddings", action="store_true",
        help="Phase 1.5 variant 1, notes/GUIDANCE.md 2026-12-11: replace the itype/"
        "ptype/ftype/btype one-hot blocks with trainable embedding tables (random "
        "init, trained end-to-end, no external pretraining) -- see "
        "model.GNN_DSE_2L_LearnedEmbed. Off by default (plain GNN_DSE_2L, one-hot).",
    )
    ap.add_argument(
        "--eval_adaptation", action="store_true",
        help="notes/GUIDANCE.md 2026-12-11: after training, also run the HLSyn "
        "few-shot adaptation protocol (eval_utils.run_adaptation_protocol) on the "
        "selected_by_val checkpoint and report after-adaptation macro Ind RMSE "
        "alongside Trans/zero-shot-Ind -- the corrected Ind metric this round "
        "evaluates variants on. Off by default (adds real compute to every run; "
        "opt in explicitly rather than changing old callers' behavior).",
    )
    ap.add_argument(
        "--typed_edges", action="store_true",
        help="Phase 1.5 Track B item 1, notes/GUIDANCE.md 2026-12-12: extend edge_attr "
        "with 4 explicit typed-edge columns [control|data|loop_carried|alias] fed "
        "directly into message passing as an input feature (reuses the closed "
        "pretraining thread's loop-carried/alias detection heuristics, this time as "
        "a model input, not a classification target) -- see "
        "features.build_edge_index_attr_typed. Adds new synthetic edges for "
        "memory-alias pairs that have no direct graph edge. Off by default.",
    )
    ap.add_argument(
        "--critical_path_feature", action="store_true",
        help="Phase 1.5 Track B item 2 (scoped down -- see domain_features.py's "
        "docstring for what's NOT implemented), notes/GUIDANCE.md 2026-12-12: append "
        "1 explicit per-node feature, weighted critical-path length in estimated "
        "latency cycles (not unweighted hop count) from any DAG entry, using a rough "
        "per-opcode latency table. Z-score normalized, fit on train kernels only. "
        "Off by default.",
    )
    ap.add_argument(
        "--ii_estimate_feature", action="store_true",
        help="Phase 1.5 Track B item 3, notes/GUIDANCE.md 2026-12-12: append 1 "
        "explicit per-node feature, a recurrence-distance/Initiation-Interval "
        "lower-bound estimate per loop (built on item 1's loop-carried-dependency "
        "detection and item 2's weighted critical path) -- see "
        "domain_features.compute_ii_estimate. Z-score normalized, fit on train "
        "kernels only. Off by default.",
    )
    ap.add_argument(
        "--delta_loss_weight", type=float, default=0.0,
        help="delta-consistency-training-spec.md: weight on a pairwise margin loss over "
             "mined Trans-kernel, train-split-only pragma-edit pairs (see "
             "delta_pairs_utils.load_train_only_delta_pairs), added to the regression loss "
             "each training step. 0.0 (default) disables this entirely -- opt-in, isolated "
             "to the plain baseline (no --structural_features/--decoupled_feature/etc, "
             "--learned_embeddings, or --joint_*_weight) to avoid confounding an untested "
             "training-objective change with an untested architecture change.",
    )
    ap.add_argument("--delta_margin", type=float, default=0.1, help="margin for the pairwise delta-consistency loss")
    ap.add_argument("--delta_batch_size", type=int, default=32, help="pairs sampled per training step for the delta-consistency loss")
    ap.add_argument("--delta_pairs_path", default=DEFAULT_DELTA_PAIRS_PATH)
    ap.add_argument(
        "--decoupled_feature", choices=["critical_path", "ii_estimate"], default=None,
        help="Phase 1.5 (GUIDANCE.md 2026-12-14, item 1): inject the named structural "
        "feature via a DECOUPLED projection (model.GNN_DSE_2L_DecoupledStruct) instead "
        "of raw concatenation into the node-feature vector -- its own small learned "
        "MLP projects it into hidden space, added to the node embedding right after "
        "conv_first's own projection (GPS/Graphormer pattern), not concatenated into "
        "the raw input. Mutually exclusive with --critical_path_feature/"
        "--ii_estimate_feature/--structural_features/--learned_embeddings (those all "
        "change in_dim; this doesn't touch in_dim at all). Off by default.",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    external_encoders, encoders_tag = None, None
    if args.encoders_from:
        with open(args.encoders_from, "rb") as f:
            external_encoders = pickle.load(f)
        encoders_tag = "extvocab"
        print(f"featurizing HLSyn through external encoders from {args.encoders_from}")

    joint_vicreg = args.joint_vicreg_weight > 0
    joint_ema = args.joint_ema_weight > 0
    joint_sigreg = args.joint_sigreg_weight > 0
    if sum([joint_vicreg, joint_ema, joint_sigreg]) > 1:
        raise ValueError("--joint_vicreg_weight/--joint_ema_weight/--joint_sigreg_weight are mutually exclusive")
    if (joint_vicreg or joint_ema or joint_sigreg) and args.task != "regression":
        raise ValueError(
            "--joint_vicreg_weight/--joint_ema_weight/--joint_sigreg_weight > 0 is only "
            "supported for --task regression"
        )

    if args.learned_embeddings and (args.structural_features or args.critical_path_feature or args.ii_estimate_feature):
        raise ValueError(
            "--learned_embeddings + --structural_features/--critical_path_feature/"
            "--ii_estimate_feature not supported: GNN_DSE_2L_LearnedEmbed's projector "
            "assumes the fixed 158-col one-hot layout with nothing appended after "
            "btype, so extra columns would silently get dropped rather than fed to "
            "the model."
        )
    if args.delta_loss_weight > 0 and (
        args.task != "regression" or args.structural_features or args.critical_path_feature
        or args.ii_estimate_feature or args.decoupled_feature or args.learned_embeddings
        or joint_vicreg or joint_ema or joint_sigreg
    ):
        raise ValueError(
            "--delta_loss_weight > 0 is only supported on the plain regression baseline "
            "(delta-consistency-training-spec.md tests the training objective in isolation "
            "first, before combining with any architecture/feature change)."
        )
    if args.decoupled_feature and (
        args.structural_features or args.critical_path_feature or args.ii_estimate_feature
        or args.learned_embeddings or joint_vicreg or joint_ema or joint_sigreg
    ):
        raise ValueError(
            "--decoupled_feature is mutually exclusive with --structural_features/"
            "--critical_path_feature/--ii_estimate_feature (redundant -- same "
            "underlying feature via a different injection path) and with "
            "--learned_embeddings/--joint_*_weight (the joint_* inline forward "
            "functions and GNN_DSE_2L_LearnedEmbed don't know about the extra "
            "x_struct argument GNN_DSE_2L_DecoupledStruct needs)."
        )

    encoders, graph_assets, splits = load_or_build_dataset(
        args.task, args.split_seed, force_regen=args.force_regen,
        encoders=external_encoders, encoders_tag=encoders_tag,
        with_pretrain_aux=joint_vicreg or joint_ema or joint_sigreg,
        structural_features=args.structural_features,
        numeric_normalize=args.numeric_normalize,
        typed_edges=args.typed_edges,
        critical_path_feature=args.critical_path_feature,
        ii_estimate_feature=args.ii_estimate_feature,
        decoupled_feature=args.decoupled_feature,
    )
    extra_node_dims = (
        (3 if args.structural_features else 0)
        + (1 if args.critical_path_feature else 0)
        + (1 if args.ii_estimate_feature else 0)
    )
    in_dim = encoders.node_dim + extra_node_dims
    from features import TYPED_EDGE_DIM
    edge_dim = encoders.edge_dim + (TYPED_EDGE_DIM if args.typed_edges else 0)
    print(
        f"train={len(splits['train'])} val={len(splits['val'])} "
        f"trans_test={len(splits['trans_test'])} ind_test={len(splits['ind_test'])}"
    )
    print(f"node feature dim: {in_dim} (base {encoders.node_dim} + extra {extra_node_dims}), edge feature dim: {edge_dim} (typed_edges={args.typed_edges}, decoupled_feature={args.decoupled_feature})")

    targets = REGRESSION_TARGETS if args.task == "regression" else ["valid"]
    if args.decoupled_feature:
        from model import GNN_DSE_2L_DecoupledStruct

        model = GNN_DSE_2L_DecoupledStruct(
            in_dim=encoders.node_dim, edge_dim=edge_dim, targets=targets, struct_dim=1,
        ).to(device)
        print(f"decoupled-projection structural feature enabled: {args.decoupled_feature}")
    elif args.learned_embeddings:
        from model import GNN_DSE_2L_LearnedEmbed
        from features import PTYPE_CATEGORIES

        model = GNN_DSE_2L_LearnedEmbed(
            ntype_dim=len(encoders.ntype.categories_[0]),
            ptype_dim=len(PTYPE_CATEGORIES),
            itype_dim=len(encoders.itype.categories_[0]),
            ftype_dim=len(encoders.ftype.categories_[0]),
            btype_dim=len(encoders.btype.categories_[0]),
            edge_dim=edge_dim, targets=targets,
        ).to(device)
        print(
            f"learned embeddings enabled: itype_emb=32 ftype_emb=8 btype_emb=24 "
            f"ptype_emb=8 (model in_dim={model.embed.out_dim})"
        )
    else:
        model = GNN_DSE_2L(in_dim=in_dim, edge_dim=edge_dim, targets=targets).to(device)
    if args.pretrained_encoder:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
        from pretrain_model import transplant_encoder_weights

        ckpt = torch.load(args.pretrained_encoder, map_location=device)
        if args.transplant_mode == "full" and (
            ckpt.get("node_dim") != encoders.node_dim or ckpt.get("edge_dim") != encoders.edge_dim
        ):
            raise ValueError(
                f"--transplant_mode full requires exact dims: pretrained encoder has "
                f"node_dim={ckpt.get('node_dim')} edge_dim={ckpt.get('edge_dim')}, this run's "
                f"encoders have node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}. "
                f"Pass --encoders_from pointing at the pretraining run's own vocabulary "
                f"(see {ckpt.get('encoders_path')!r}) to featurize HLSyn through the same "
                f"vocab, or use --transplant_mode conv_layers_only instead."
            )
        missing, unexpected = transplant_encoder_weights(
            model, ckpt["encoder_state"], mode=args.transplant_mode
        )
        print(f"loaded pretrained encoder from {args.pretrained_encoder} (mode={args.transplant_mode})")
        print(f"  missing keys: {missing}")
        print(f"  unexpected keys (expected: none): {unexpected}")
    if args.init_from_checkpoint:
        ckpt = torch.load(args.init_from_checkpoint, map_location=device)
        if ckpt.get("node_dim") != encoders.node_dim or ckpt.get("edge_dim") != encoders.edge_dim:
            raise ValueError(
                f"--init_from_checkpoint requires exact dims: checkpoint has "
                f"node_dim={ckpt.get('node_dim')} edge_dim={ckpt.get('edge_dim')}, this run's "
                f"encoders have node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}."
            )
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
        print(f"initialized full model from {args.init_from_checkpoint} "
              f"(its own best_val_epoch={ckpt.get('best_val_epoch')})")
        print(f"  missing keys (expected: none): {missing}")
        print(f"  unexpected keys (expected: none): {unexpected}")
    joint_aux = None
    ema_encoder = None
    if joint_vicreg or joint_ema or joint_sigreg:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
        from pretrain_model import Predictor, EdgeClassifier

        class JointAuxModules(nn.Module):
            """mask_token/predictor/edge_classifier shared by both item 3's
            joint VICReg training and item 2's joint EMA/BYOL variant -- same
            architecture pretrain_model.PretrainModel uses, just living
            alongside GNN_DSE_2L instead of a separate model so both train
            end-to-end on the one regression+self-supervised objective."""

            def __init__(self, in_dim, hidden=HIDDEN):
                super().__init__()
                self.mask_token = nn.Parameter(torch.zeros(in_dim))
                nn.init.normal_(self.mask_token, std=0.02)
                self.predictor = Predictor(hidden)
                self.edge_classifier = EdgeClassifier(hidden)

        joint_aux = JointAuxModules(in_dim).to(device)
        if joint_vicreg:
            print(f"joint VICReg training enabled: weight={args.joint_vicreg_weight}, aux_weight={args.joint_aux_weight}")
        elif joint_ema:
            from pretrain_model import Encoder

            ema_encoder = Encoder(in_dim, encoders.edge_dim).to(device)
            ema_encoder.conv_first.load_state_dict(model.conv_first.state_dict())
            for e_conv, m_conv in zip(ema_encoder.conv_layers, model.conv_layers):
                e_conv.load_state_dict(m_conv.state_dict())
            for p in ema_encoder.parameters():
                p.requires_grad_(False)
            ema_encoder.eval()
            print(
                f"joint EMA/BYOL training enabled: weight={args.joint_ema_weight}, "
                f"aux_weight={args.joint_aux_weight}, momentum={args.ema_momentum}"
            )
        else:
            print(
                f"joint SIGReg training enabled: weight={args.joint_sigreg_weight}, "
                f"aux_weight={args.joint_aux_weight}, directions={args.sigreg_directions}"
            )

    opt_params = list(model.parameters()) + (list(joint_aux.parameters()) if joint_aux else [])
    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    scheduler = None
    if args.lr_schedule == "cosine":
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

        warmup_epochs = max(1, int(args.lr_warmup_frac * args.epochs))
        if warmup_epochs < args.epochs:
            scheduler = SequentialLR(
                opt,
                schedulers=[
                    LinearLR(opt, start_factor=0.1, total_iters=warmup_epochs),
                    CosineAnnealingLR(opt, T_max=args.epochs - warmup_epochs),
                ],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = CosineAnnealingLR(opt, T_max=args.epochs)
        print(f"LR schedule: cosine, warmup_epochs={warmup_epochs}/{args.epochs}")
    elif args.lr_schedule == "plateau":
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        scheduler = ReduceLROnPlateau(
            opt, mode="min", patience=args.lr_plateau_patience, factor=args.lr_plateau_factor,
        )
        print(f"LR schedule: plateau, patience={args.lr_plateau_patience}, factor={args.lr_plateau_factor}")
    else:
        print("LR schedule: none (fixed LR) -- only intended for faithful protocol replication, not new experiments")

    delta_pairs = []
    if args.delta_loss_weight > 0:
        delta_pairs, _ = load_train_only_delta_pairs(args.delta_pairs_path, splits["train"].records)
        print(f"delta-consistency training enabled: weight={args.delta_loss_weight} margin={args.delta_margin} "
              f"batch_size={args.delta_batch_size} -- {len(delta_pairs)} Trans-kernel, train-split-only pairs loaded")
        if not delta_pairs:
            raise ValueError(f"--delta_loss_weight > 0 but no usable pairs found at {args.delta_pairs_path}")

    train_loader = to_loader(splits["train"], args.batch_size, shuffle=True)
    val_loader = to_loader(splits["val"], args.batch_size, shuffle=False)
    trans_test_loader = to_loader(splits["trans_test"], args.batch_size, shuffle=False)
    ind_test_loader = to_loader(splits["ind_test"], args.batch_size, shuffle=False)

    best_val = float("inf")
    best_state = None
    best_val_epoch = None
    best_ind = float("inf")
    best_ind_state = None
    best_ind_epoch = None
    epochs_no_improve = 0
    start_epoch = 0

    ckpt_tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    ckpt_path = args.checkpoint or os.path.join(
        os.path.dirname(__file__), "..", "..", "cache",
        f"ckpt_{args.task}_seed{args.split_seed}{ckpt_tag_suffix}.pt",
    )
    wandb_run = wandb_utils.init_run(
        project="chip-design-phase1",
        name=f"{args.task}_seed{args.split_seed}{ckpt_tag_suffix}",
        config=vars(args),
        enabled=not args.no_wandb,
    )
    # Auto-resume (2026-12-10 standing rule): no flag needed -- see
    # harp_train.py's identical block for the incident history. Falls back
    # to a fresh start if the checkpoint exists but fails to load.
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            opt.load_state_dict(ckpt["opt_state"])
            if "scaler_state" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state"])
            if scheduler is not None and ckpt.get("scheduler_state") is not None:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            if joint_aux is not None and "joint_aux_state" in ckpt:
                joint_aux.load_state_dict(ckpt["joint_aux_state"])
            if ema_encoder is not None and ckpt.get("ema_encoder_state") is not None:
                ema_encoder.load_state_dict(ckpt["ema_encoder_state"])
            best_val = ckpt["best_val"]
            best_state = ckpt["best_state"]
            best_val_epoch = ckpt.get("best_val_epoch")
            best_ind = ckpt.get("best_ind", float("inf"))
            best_ind_state = ckpt.get("best_ind_state")
            best_ind_epoch = ckpt.get("best_ind_epoch")
            epochs_no_improve = ckpt["epochs_no_improve"]
            start_epoch = ckpt["epoch"] + 1
            torch.set_rng_state(ckpt["rng_state"].cpu())
            print(f"resumed from {ckpt_path} at epoch {start_epoch} (best_val={best_val:.4f})")
        except Exception as e:
            print(f"WARNING: checkpoint at {ckpt_path} exists but failed to load ({e!r}) -- starting fresh from epoch 0")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            opt.zero_grad()
            if joint_vicreg:
                loss, _, _, _ = joint_regression_step(
                    model, joint_aux, batch, device, use_amp=use_amp,
                    vicreg_weight=args.joint_vicreg_weight, aux_weight=args.joint_aux_weight,
                )
            elif joint_ema:
                loss, _, _, _ = joint_ema_step(
                    model, ema_encoder, joint_aux, batch, device, use_amp=use_amp,
                    ema_weight=args.joint_ema_weight, aux_weight=args.joint_aux_weight,
                )
            elif joint_sigreg:
                loss, _, _, _ = joint_sigreg_step(
                    model, joint_aux, batch, device, use_amp=use_amp,
                    sigreg_weight=args.joint_sigreg_weight, aux_weight=args.joint_aux_weight,
                    sigreg_directions=args.sigreg_directions,
                )
            elif args.task == "regression":
                loss, _, _ = regression_step(model, batch, device, use_amp=use_amp)
                if delta_pairs:
                    loss = loss + args.delta_loss_weight * delta_consistency_loss(
                        model, delta_pairs, splits["train"], device, args.delta_batch_size, args.delta_margin, use_amp=use_amp,
                    )
            else:
                loss, _, _ = classification_step(model, batch, device, use_amp=use_amp)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if joint_ema:
                from pretrain_model import ema_update_encoder

                ema_update_encoder(ema_encoder, model.conv_first, model.conv_layers, args.ema_momentum)
            total_loss += loss.item()
            n_batches += 1

        if args.task == "regression":
            val_metrics = evaluate_regression(model, val_loader, device, use_amp=use_amp)
            val_score = val_metrics["ALL"]
            ind_metrics_epoch = evaluate_regression(model, ind_test_loader, device, use_amp=use_amp)
            ind_score = ind_metrics_epoch["ALL"]
            msg = (
                f"epoch {epoch} train_loss={total_loss / n_batches:.4f} "
                f"val_ALL_rmse={val_score:.4f} ind_ALL_rmse={ind_score:.4f}"
            )
        else:
            val_metrics = evaluate_classification(model, val_loader, device, use_amp=use_amp)
            val_score = -val_metrics["f1"]
            ind_metrics_epoch = evaluate_classification(model, ind_test_loader, device, use_amp=use_amp)
            ind_score = -ind_metrics_epoch["f1"]
            msg = (
                f"epoch {epoch} train_loss={total_loss / n_batches:.4f} "
                f"val_f1={val_metrics['f1']:.4f} ind_f1={ind_metrics_epoch['f1']:.4f}"
            )

        print(f"{msg} lr={opt.param_groups[0]['lr']:.2e} ({time.time() - t0:.1f}s)")
        wandb_log_metrics = {"train_loss": total_loss / n_batches, "lr": opt.param_groups[0]["lr"]}
        if args.task == "regression":
            wandb_log_metrics.update({"val_ALL_rmse": val_score, "ind_ALL_rmse": ind_score})
        else:
            wandb_log_metrics.update({"val_f1": val_metrics["f1"], "ind_f1": ind_metrics_epoch["f1"]})
        wandb_utils.log(wandb_run, wandb_log_metrics, step=epoch)

        if scheduler is not None:
            if args.lr_schedule == "plateau":
                scheduler.step(val_score)
            else:
                scheduler.step()

        improved_val = val_score < best_val
        if improved_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_epoch = epoch

        improved_ind = ind_score < best_ind
        if improved_ind:
            best_ind = ind_score
            best_ind_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ind_epoch = epoch

        selected_improved = improved_ind if args.select_by == "ind" else improved_val
        if selected_improved:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"early stopping at epoch {epoch} (selected_by={args.select_by})")
                break

        if (epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1:
            atomic_save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                    "joint_aux_state": joint_aux.state_dict() if joint_aux is not None else None,
                    "ema_encoder_state": ema_encoder.state_dict() if ema_encoder is not None else None,
                    "best_val": best_val,
                    "best_state": best_state,
                    "best_val_epoch": best_val_epoch,
                    "best_ind": best_ind,
                    "best_ind_state": best_ind_state,
                    "best_ind_epoch": best_ind_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "rng_state": torch.get_rng_state(),
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"checkpoint saved at epoch {epoch} -> {ckpt_path}")

    print(f"best_val={best_val:.4f} at epoch {best_val_epoch}; best_ind={best_ind:.4f} at epoch {best_ind_epoch}")

    results = {}
    for label, state, sel_epoch in [
        ("selected_by_val", best_state, best_val_epoch),
        ("selected_by_ind", best_ind_state, best_ind_epoch),
    ]:
        model.load_state_dict(state)
        tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
        best_model_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "notes",
            f"best_model_{args.task}_seed{args.split_seed}{tag_suffix}_{label}.pt",
        )
        atomic_save({"model_state": state, "epoch": sel_epoch, "args": vars(args)}, best_model_path)
        print(f"saved {label} model (epoch {sel_epoch}) -> {best_model_path}")

        if args.task == "regression":
            trans_metrics = evaluate_regression(model, trans_test_loader, device, use_amp=use_amp)
            ind_metrics = evaluate_regression(model, ind_test_loader, device, use_amp=use_amp)
        else:
            trans_metrics = evaluate_classification(model, trans_test_loader, device, use_amp=use_amp)
            ind_metrics = evaluate_classification(model, ind_test_loader, device, use_amp=use_amp)

        print(f"=== {label} (epoch {sel_epoch}): Trans test ===")
        print(json.dumps(trans_metrics, indent=2))
        print(f"=== {label} (epoch {sel_epoch}): Ind test ===")
        print(json.dumps(ind_metrics, indent=2))

        results[label] = {"epoch": sel_epoch, "trans_test": trans_metrics, "ind_test": ind_metrics}
        wandb_utils.log(wandb_run, {
            f"{label}/trans_test_ALL": trans_metrics["ALL"] if args.task == "regression" else trans_metrics["f1"],
            f"{label}/ind_test_ALL": ind_metrics["ALL"] if args.task == "regression" else ind_metrics["f1"],
        })

        if args.eval_adaptation and args.task == "regression" and label == "selected_by_val":
            from eval_utils import run_adaptation_protocol, default_forward_fn

            def model_factory():
                if args.decoupled_feature:
                    from model import GNN_DSE_2L_DecoupledStruct

                    return GNN_DSE_2L_DecoupledStruct(
                        in_dim=encoders.node_dim, edge_dim=edge_dim, targets=targets, struct_dim=1,
                    ).to(device)
                if args.learned_embeddings:
                    from model import GNN_DSE_2L_LearnedEmbed
                    from features import PTYPE_CATEGORIES

                    return GNN_DSE_2L_LearnedEmbed(
                        ntype_dim=len(encoders.ntype.categories_[0]), ptype_dim=len(PTYPE_CATEGORIES),
                        itype_dim=len(encoders.itype.categories_[0]), ftype_dim=len(encoders.ftype.categories_[0]),
                        btype_dim=len(encoders.btype.categories_[0]), edge_dim=edge_dim, targets=targets,
                    ).to(device)
                return GNN_DSE_2L(in_dim=in_dim, edge_dim=edge_dim, targets=targets).to(device)

            print(f"=== {label}: running HLSyn few-shot adaptation protocol ===")
            adapt_results = run_adaptation_protocol(
                model_factory, state, splits["ind_test"], device, verbose=False,
                forward_fn=_model_forward_for_eval_utils if args.decoupled_feature else default_forward_fn,
            )
            print(f"before_adaptation macro: {adapt_results['before_adaptation_macro']:.4f}")
            print(f"after_adaptation macro: {adapt_results['after_adaptation_macro']:.4f}")
            results[label]["adaptation"] = adapt_results
            wandb_utils.log(wandb_run, {
                f"{label}/before_adaptation_macro": adapt_results["before_adaptation_macro"],
                f"{label}/after_adaptation_macro": adapt_results["after_adaptation_macro"],
            })

    out_path = args.out or os.path.join(
        os.path.dirname(__file__), "..", "..", "notes", f"results_{args.task}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")

    wandb_utils.finish(wandb_run)


if __name__ == "__main__":
    main()
