"""Phase 1.5 Step 2, item 2 (GUIDANCE.md 2026-12-05): pretrain on HARP's
pragma-containing kernels instead of the pragma-free ProGraML corpus.
Same VICReg + auxiliary edge-classification objective, same masking
policy as pretrain_train.py -- this is testing the corpus/pragma-presence
variable specifically, not re-deciding anything else. See
pretrain_dataset_harp.py's docstring for why this reuses HLSyn's own
gexf/JSON loaders directly instead of needing a protobuf conversion step.

Usage:
  python convert_harp_to_json.py ...   # one-time, see that file's docstring
  python pretrain_train_harp.py --designs_dir ../../../data/harp_designs \
    --graphs_dir ../../../data/harp_graphs --epochs 30
"""
import argparse
import functools
import os
import pickle
import sys
import time

print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrain_dataset_harp import HarpPretrainDataset, fit_harp_encoders  # noqa: E402
from pretrain_model import PretrainModel, vicreg_loss  # noqa: E402


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs_dir", required=True)
    ap.add_argument("--graphs_dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux_weight", type=float, default=1.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoders_out", required=True, help="where to save the fitted-on-HARP GraphEncoders")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint_every", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    use_amp = not args.no_amp and device.type == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    encoders, _ = fit_harp_encoders(args.designs_dir, args.graphs_dir)
    print(f"HARP-fit encoders: node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}")
    os.makedirs(os.path.dirname(args.encoders_out), exist_ok=True)
    with open(args.encoders_out, "wb") as f:
        pickle.dump(encoders, f)

    full_dataset = HarpPretrainDataset(args.designs_dir, args.graphs_dir, encoders, seed=args.seed)
    n = len(full_dataset)
    n_val = max(1, int(n * args.val_frac))
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    print(f"HARP pretrain corpus: {n} design points total, train={len(train_idx)} val={len(val_idx)}")

    train_loader = DataLoader(
        torch.utils.data.Subset(full_dataset, train_idx), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(full_dataset, val_idx), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
    )

    model = PretrainModel(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    ckpt_path = args.checkpoint or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "cache", "pretrain_harp_ckpt.pt",
    )
    start_epoch = 0
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch}")

    def run_batch(batch):
        batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z_masked, z_full = model(batch.x, batch.edge_index, batch.edge_attr, batch.mask_indices)
            pred = model.predictor(z_masked[batch.mask_indices])
        total, components = vicreg_loss(z_masked.float(), z_full.float(), pred.float(), batch.mask_indices)

        aux_loss = torch.tensor(0.0, device=device)
        aux_acc = None
        if batch.pair_src.numel() > 0:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model.edge_classifier(z_full, batch.pair_src, batch.pair_dst)
            aux_loss = F.cross_entropy(logits.float(), batch.pair_label)
            aux_acc = (logits.argmax(dim=-1) == batch.pair_label).float().mean().item()
        loss = total + args.aux_weight * aux_loss
        return loss, components, aux_loss.item(), aux_acc

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        sums = {"loss": 0.0, "invariance": 0.0, "variance": 0.0, "covariance": 0.0, "aux_loss": 0.0}
        n_batches = 0
        for batch in train_loader:
            opt.zero_grad()
            loss, components, aux_loss, _ = run_batch(batch)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sums["loss"] += loss.item()
            for k, v in components.items():
                sums[k] += v
            sums["aux_loss"] += aux_loss
            n_batches += 1

        msg = " ".join(f"{k}={v / max(n_batches, 1):.4f}" for k, v in sums.items())
        print(f"epoch {epoch} train {msg} ({time.time() - t0:.1f}s)")

        model.eval()
        val_sums = {"loss": 0.0, "aux_acc": 0.0}
        n_val_batches, n_aux_batches = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, components, aux_loss, aux_acc = run_batch(batch)
                val_sums["loss"] += loss.item()
                if aux_acc is not None:
                    val_sums["aux_acc"] += aux_acc
                    n_aux_batches += 1
                n_val_batches += 1
        val_loss = val_sums["loss"] / max(n_val_batches, 1)
        val_aux_acc = val_sums["aux_acc"] / max(n_aux_batches, 1)
        print(f"epoch {epoch} val loss={val_loss:.4f} aux_edge_acc={val_aux_acc:.4f}")

        if (epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(),
                },
                ckpt_path,
            )
            print(f"checkpoint saved -> {ckpt_path}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(
        {
            "encoder_state": model.encoder.state_dict(),
            "node_dim": encoders.node_dim,
            "edge_dim": encoders.edge_dim,
            "encoders_path": os.path.abspath(args.encoders_out),
        },
        args.out,
    )
    print(f"saved pretrained encoder -> {args.out}")


if __name__ == "__main__":
    main()
