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
import sys
import time

print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import REGRESSION_TARGETS, build_dataset, speedup_log2_to_perf
from model import GNN_DSE_2L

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


def load_or_build_dataset(task, split_seed, force_regen=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"splits_{task}_seed{split_seed}.pkl")
    if os.path.exists(cache_path) and not force_regen:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    encoders, graph_assets, splits = build_dataset(
        DESIGNS_DIR, GRAPHS_DIR, task=task, split_seed=split_seed
    )
    with open(cache_path, "wb") as f:
        pickle.dump((encoders, graph_assets, splits), f)
    return encoders, graph_assets, splits


def to_loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def regression_step(model, batch, device):
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    losses = {}
    for i, t in enumerate(REGRESSION_TARGETS):
        pred = out[t]
        target = batch.y[:, i]
        losses[t] = F.mse_loss(pred, target)
    total = sum(losses.values())
    return total, losses, out


def classification_step(model, batch, device):
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    logits = out["valid"]
    target = batch.y[:, 0]
    loss = F.binary_cross_entropy_with_logits(logits, target)
    return loss, logits, target


@torch.no_grad()
def evaluate_regression(model, loader, device):
    model.eval()
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    perf_sq_err_raw = 0.0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        bsz = batch.y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t], batch.y[:, i], reduction="sum").item()
        perf_pred_raw = speedup_log2_to_perf(out["perf"].float())
        perf_true_raw = batch.raw_perf.squeeze(-1).float()
        perf_sq_err_raw += ((perf_pred_raw - perf_true_raw) ** 2).sum().item()
    rmse = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    rmse["ALL"] = sum(rmse.values())
    rmse["perf_raw_rmse"] = math.sqrt(perf_sq_err_raw / n)
    return rmse


@torch.no_grad()
def evaluate_classification(model, loader, device):
    model.eval()
    correct, n, tp, fp, fn = 0, 0, 0, 0, 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        pred = (torch.sigmoid(out["valid"]) >= 0.5).float()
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
    ap.add_argument("--force_regen", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--split_seed", type=int, default=123, help="seed for the kernels_inductive train/val/trans_test split")
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None, help="path to periodic checkpoint .pt file")
    ap.add_argument("--checkpoint_every", type=int, default=5)
    ap.add_argument("--resume", action="store_true", help="resume from --checkpoint if it exists")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    encoders, graph_assets, splits = load_or_build_dataset(
        args.task, args.split_seed, force_regen=args.force_regen
    )
    print(
        f"train={len(splits['train'])} val={len(splits['val'])} "
        f"trans_test={len(splits['trans_test'])} ind_test={len(splits['ind_test'])}"
    )
    print(f"node feature dim: {encoders.node_dim}, edge feature dim: {encoders.edge_dim}")

    targets = REGRESSION_TARGETS if args.task == "regression" else ["valid"]
    model = GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=targets).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_loader = to_loader(splits["train"], args.batch_size, shuffle=True)
    val_loader = to_loader(splits["val"], args.batch_size, shuffle=False)
    trans_test_loader = to_loader(splits["trans_test"], args.batch_size, shuffle=False)
    ind_test_loader = to_loader(splits["ind_test"], args.batch_size, shuffle=False)

    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0
    start_epoch = 0

    ckpt_path = args.checkpoint or os.path.join(
        os.path.dirname(__file__), "..", "..", "cache",
        f"ckpt_{args.task}_seed{args.split_seed}.pt",
    )
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        best_val = ckpt["best_val"]
        best_state = ckpt["best_state"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        start_epoch = ckpt["epoch"] + 1
        torch.set_rng_state(ckpt["rng_state"])
        print(f"resumed from {ckpt_path} at epoch {start_epoch} (best_val={best_val:.4f})")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            opt.zero_grad()
            if args.task == "regression":
                loss, _, _ = regression_step(model, batch, device)
            else:
                loss, _, _ = classification_step(model, batch, device)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1

        if args.task == "regression":
            val_metrics = evaluate_regression(model, val_loader, device)
            val_score = val_metrics["ALL"]
            msg = f"epoch {epoch} train_loss={total_loss / n_batches:.4f} val_ALL_rmse={val_score:.4f}"
        else:
            val_metrics = evaluate_classification(model, val_loader, device)
            val_score = -val_metrics["f1"]
            msg = f"epoch {epoch} train_loss={total_loss / n_batches:.4f} val_f1={val_metrics['f1']:.4f}"

        print(f"{msg} ({time.time() - t0:.1f}s)")

        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "best_val": best_val,
                    "best_state": best_state,
                    "epochs_no_improve": epochs_no_improve,
                    "rng_state": torch.get_rng_state(),
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"checkpoint saved at epoch {epoch} -> {ckpt_path}")

    model.load_state_dict(best_state)

    best_model_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "notes",
        f"best_model_{args.task}_seed{args.split_seed}.pt",
    )
    torch.save({"model_state": best_state, "best_val": best_val, "args": vars(args)}, best_model_path)
    print(f"saved best model -> {best_model_path}")

    if args.task == "regression":
        trans_metrics = evaluate_regression(model, trans_test_loader, device)
        ind_metrics = evaluate_regression(model, ind_test_loader, device)
    else:
        trans_metrics = evaluate_classification(model, trans_test_loader, device)
        ind_metrics = evaluate_classification(model, ind_test_loader, device)

    print("=== Trans test ===")
    print(json.dumps(trans_metrics, indent=2))
    print("=== Ind test ===")
    print(json.dumps(ind_metrics, indent=2))

    out_path = args.out or os.path.join(
        os.path.dirname(__file__), "..", "..", "notes", f"results_{args.task}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"trans_test": trans_metrics, "ind_test": ind_metrics}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
