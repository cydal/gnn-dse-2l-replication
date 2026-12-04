"""Item 1, notes/GUIDANCE.md 2026-12-06 (highest priority): genuine
supervised pretraining on HARP's real QoR labels (v20/v21, not v18 --
v18 likely overlaps/duplicates HLSyn's own SDX source data). Pretrains
GNN_DSE_2L's FULL architecture (encoder + regression heads) as an
ordinary regression task on HARP's labeled design points, then the
resulting full checkpoint can be used as --init_from_checkpoint for
train.py to fine-tune on HLSyn -- the standard transfer-learning recipe
(pretrain on a related labeled task, fine-tune on the target task),
unlike every self-supervised variant tried so far.

Reuses dataset.py's existing build_records_for_kernel/build_graph_assets/
LazyDesignPointDataset directly -- convert_harp_to_json.py already wrote
HARP's v20/v21 data in HLSyn's own JSON schema, and the graphs are the
same gexf convention, so no new data-loading code is needed at all, just
a different (designs_dir, graphs_dir) pointed at HARP's converted data
and HLSyn's own fitted encoders (same node_dim/edge_dim as fine-tuning,
so the resulting checkpoint is directly loadable, no transplant-mode
plumbing needed).

Toolchain version drift means HARP's label scale may differ from
HLSyn's -- not corrected for here, per GUIDANCE.md: pretrain in HARP's
own native normalization, fine-tune in HLSyn's own, let fine-tuning
handle the adaptation.

Item 3, notes/GUIDANCE.md 2026-12-07 (highest-value new experiment):
optionally adds SIGReg's structural self-supervision (--sigreg_weight)
*alongside* the supervised regression loss in this same pretraining
phase -- not instead of it. Motivation: item 1 alone got the closest
Trans RMSE of any pretraining variant but cost more on Ind generalization
than it gained on Trans; item 3 2026-12-06 showed SIGReg doesn't carry
VICReg's competing-objective problem in the (separate) fine-tuning joint
harness. Hypothesis here: item 1's Ind regression came from pretraining
only ever seeing HARP's narrow supervised signal, with nothing pushing
toward general structural robustness -- adding SIGReg might recover some
generalization without losing item 1's Trans gain. Reuses dataset.py's
`with_pretrain_aux` machinery (mask_indices only; the typed-edge-pair
fields it also attaches are unused here, no edge-classification task in
this recipe) and pretrain_model.sigreg_total_loss/Predictor, mirroring
train.py's joint_sigreg_step's inline encoder-forward pattern.

Usage:
  python pretrain_supervised_harp.py \
    --harp_designs_dir ../../../data/harp_v2021_designs \
    --harp_graphs_dir ../../../data/harp_v2021_graphs \
    --epochs 200 --out ../../../cache/pretrained_full_harp_supervised.pt \
    [--sigreg_weight 0.1 --sigreg_directions 8]
"""
import argparse
import functools
import math
import os
import random
import sys
import time

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import fit_encoders  # noqa: E402
from graphs import kernel_names  # noqa: E402
from dataset import (  # noqa: E402
    REGRESSION_TARGETS, build_graph_assets, build_records_for_kernel, LazyDesignPointDataset,
    speedup_log2_to_perf,
)
from model import GNN_DSE_2L, HIDDEN  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrain_model import Predictor, sigreg_total_loss  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "data")
HLSYN_DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
HLSYN_GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    for batch in loader:
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        bsz = batch.y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t].float(), batch.y[:, i], reduction="sum").item()
    rmse = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    rmse["ALL"] = sum(rmse.values())
    return rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harp_designs_dir", required=True)
    ap.add_argument("--harp_graphs_dir", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint_every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--sigreg_weight", type=float, default=0.0,
        help="item 3, notes/GUIDANCE.md 2026-12-07: add SIGReg's structural "
        "self-supervision (invariance + sketched characteristic-function "
        "normality test, see pretrain_model.sigreg_total_loss) alongside the "
        "supervised regression loss, same pretraining phase, not a separate "
        "one. 0.0 (default) disables this -- exact original item-1 recipe.",
    )
    ap.add_argument(
        "--sigreg_directions", type=int, default=8,
        help="number of random hyperspherical directions for the sketched "
        "normality test (only used when --sigreg_weight > 0).",
    )
    ap.add_argument(
        "--structural_features", action="store_true",
        help="notes/GUIDANCE.md 2026-12-08: pretrain with item 4's 3 "
        "explicit structural columns appended too (see structural_features.py), "
        "so the pretrained conv_first matches train.py's --structural_features "
        "in_dim for a clean --init_from_checkpoint load. Off by default -- "
        "original item-1/item-3 recipe unaffected.",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    sigreg_enabled = args.sigreg_weight > 0
    print(f"device: {device}, amp: {use_amp}, sigreg_enabled: {sigreg_enabled}, structural_features: {args.structural_features}")

    hlsyn_kernels = kernel_names(HLSYN_DESIGNS_DIR)
    encoders, _ = fit_encoders(HLSYN_GRAPHS_DIR, hlsyn_kernels)
    print(f"HLSyn-fitted encoders (shared with fine-tuning): node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}")
    in_dim = encoders.node_dim + (3 if args.structural_features else 0)

    harp_kernels = kernel_names(args.harp_designs_dir)
    print(f"HARP kernels: {len(harp_kernels)}")
    _, graph_cache = fit_encoders(args.harp_graphs_dir, harp_kernels)  # only need graph_cache; encoders already fixed above
    graph_assets = build_graph_assets(
        args.harp_graphs_dir, harp_kernels, encoders, graph_cache, with_pretrain_aux=sigreg_enabled,
        structural_features=args.structural_features,
    )

    all_records = []
    for kernel in harp_kernels:
        all_records.extend(build_records_for_kernel(args.harp_designs_dir, kernel, "regression"))
    print(f"HARP design points (perf>=100 filter, same as HLSyn's own): {len(all_records)}")

    rng = random.Random(args.seed)
    idx = list(range(len(all_records)))
    rng.shuffle(idx)
    n_val = int(len(idx) * args.val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    full_dataset = LazyDesignPointDataset(all_records, graph_assets, encoders, with_pretrain_aux=sigreg_enabled, seed=args.seed)
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, val_idx), batch_size=args.batch_size, shuffle=False)
    print(f"train={len(train_idx)} val={len(val_idx)}")

    model = GNN_DSE_2L(in_dim=in_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS).to(device)
    opt_params = list(model.parameters())

    sigreg_aux = None
    if sigreg_enabled:
        class SigregAuxModules(nn.Module):
            """mask_token/predictor for item 3's SIGReg-alongside-supervised-
            pretraining recipe -- same architecture as train.py's
            JointAuxModules, minus the edge_classifier (no typed-edge task
            in this recipe)."""

            def __init__(self, in_dim, hidden=HIDDEN):
                super().__init__()
                self.mask_token = nn.Parameter(torch.zeros(in_dim))
                nn.init.normal_(self.mask_token, std=0.02)
                self.predictor = Predictor(hidden)

        sigreg_aux = SigregAuxModules(in_dim).to(device)
        opt_params += list(sigreg_aux.parameters())
        print(f"SIGReg-alongside-regression enabled: weight={args.sigreg_weight}, directions={args.sigreg_directions}")

    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    ckpt_path = args.checkpoint or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "cache", "pretrain_harp_supervised_ckpt.pt",
    )
    start_epoch = 0
    best_val, best_state, best_val_epoch, epochs_no_improve = float("inf"), None, None, 0
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        if sigreg_aux is not None and ckpt.get("sigreg_aux_state") is not None:
            sigreg_aux.load_state_dict(ckpt["sigreg_aux_state"])
        best_val, best_state, best_val_epoch = ckpt["best_val"], ckpt["best_state"], ckpt["best_val_epoch"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch} (best_val={best_val:.4f})")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            opt.zero_grad()
            batch = batch.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if sigreg_enabled:
                    h_full = F.elu(model.conv_first(batch.x, batch.edge_index, edge_attr=batch.edge_attr))
                    layer_outs = [h_full]
                    for conv in model.conv_layers:
                        h_full = F.elu(conv(h_full, batch.edge_index, edge_attr=batch.edge_attr))
                        layer_outs.append(h_full)
                    h_full = model.jkn(layer_outs)
                    g = model.glob(h_full, batch.batch)
                    out = {t: model.mlps[t](g).squeeze(-1) for t in model.targets}
                    loss = sum(F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))

                    x_masked = batch.x.clone()
                    x_masked[batch.mask_indices] = sigreg_aux.mask_token.to(batch.x.dtype)
                    h_masked = F.elu(model.conv_first(x_masked, batch.edge_index, edge_attr=batch.edge_attr))
                    layer_outs_m = [h_masked]
                    for conv in model.conv_layers:
                        h_masked = F.elu(conv(h_masked, batch.edge_index, edge_attr=batch.edge_attr))
                        layer_outs_m.append(h_masked)
                    h_masked = model.jkn(layer_outs_m)
                    pred = sigreg_aux.predictor(h_masked[batch.mask_indices])
                else:
                    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                    loss = sum(F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))

            if sigreg_enabled:
                sigreg_total, _ = sigreg_total_loss(
                    h_masked.float(), h_full.float(), pred.float(), batch.mask_indices,
                    sigreg_weight=25.0, num_directions=args.sigreg_directions,
                )
                loss = loss + args.sigreg_weight * sigreg_total

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()
            n_batches += 1

        val_metrics = evaluate(model, val_loader, device, use_amp)
        print(f"epoch {epoch} train_loss={total_loss / n_batches:.4f} val_ALL_rmse={val_metrics['ALL']:.4f} ({time.time() - t0:.1f}s)")

        if val_metrics["ALL"] < best_val:
            best_val = val_metrics["ALL"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

        if (epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(
                {
                    "epoch": epoch, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "sigreg_aux_state": sigreg_aux.state_dict() if sigreg_aux is not None else None,
                    "best_val": best_val, "best_state": best_state,
                    "best_val_epoch": best_val_epoch, "epochs_no_improve": epochs_no_improve,
                },
                ckpt_path,
            )
            print(f"checkpoint saved -> {ckpt_path}")

    print(f"best_val={best_val:.4f} at epoch {best_val_epoch}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(
        {"model_state": best_state, "node_dim": encoders.node_dim, "edge_dim": encoders.edge_dim, "best_val_epoch": best_val_epoch},
        args.out,
    )
    print(f"saved full supervised-pretrained model -> {args.out}")


if __name__ == "__main__":
    main()
