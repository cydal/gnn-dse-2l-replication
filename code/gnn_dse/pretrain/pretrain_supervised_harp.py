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

Usage:
  python pretrain_supervised_harp.py \
    --harp_designs_dir ../../../data/harp_v2021_designs \
    --harp_graphs_dir ../../../data/harp_v2021_graphs \
    --epochs 200 --out ../../../cache/pretrained_full_harp_supervised.pt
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
from model import GNN_DSE_2L  # noqa: E402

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
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    hlsyn_kernels = kernel_names(HLSYN_DESIGNS_DIR)
    encoders, _ = fit_encoders(HLSYN_GRAPHS_DIR, hlsyn_kernels)
    print(f"HLSyn-fitted encoders (shared with fine-tuning): node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}")

    harp_kernels = kernel_names(args.harp_designs_dir)
    print(f"HARP kernels: {len(harp_kernels)}")
    _, graph_cache = fit_encoders(args.harp_graphs_dir, harp_kernels)  # only need graph_cache; encoders already fixed above
    graph_assets = build_graph_assets(args.harp_graphs_dir, harp_kernels, encoders, graph_cache)

    all_records = []
    for kernel in harp_kernels:
        all_records.extend(build_records_for_kernel(args.harp_designs_dir, kernel, "regression"))
    print(f"HARP design points (perf>=100 filter, same as HLSyn's own): {len(all_records)}")

    rng = random.Random(args.seed)
    idx = list(range(len(all_records)))
    rng.shuffle(idx)
    n_val = int(len(idx) * args.val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    full_dataset = LazyDesignPointDataset(all_records, graph_assets, encoders)
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, val_idx), batch_size=args.batch_size, shuffle=False)
    print(f"train={len(train_idx)} val={len(val_idx)}")

    model = GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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
                out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                loss = sum(F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))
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
                    "scaler_state": scaler.state_dict(), "best_val": best_val, "best_state": best_state,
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
