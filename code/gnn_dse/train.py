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


def load_or_build_dataset(task, split_seed, force_regen=False, encoders=None, encoders_tag=None):
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag_suffix = f"_{encoders_tag}" if encoders_tag else ""
    cache_path = os.path.join(CACHE_DIR, f"splits_{task}_seed{split_seed}{tag_suffix}.pkl")
    if os.path.exists(cache_path) and not force_regen:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    built_encoders, graph_assets, splits = build_dataset(
        DESIGNS_DIR, GRAPHS_DIR, task=task, split_seed=split_seed, encoders=encoders
    )
    with open(cache_path, "wb") as f:
        pickle.dump((built_encoders, graph_assets, splits), f)
    return built_encoders, graph_assets, splits


def to_loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def regression_step(model, batch, device, use_amp=False):
    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        losses = {}
        for i, t in enumerate(REGRESSION_TARGETS):
            pred = out[t]
            target = batch.y[:, i]
            losses[t] = F.mse_loss(pred, target)
        total = sum(losses.values())
    return total, losses, out


def classification_step(model, batch, device, use_amp=False):
    batch = batch.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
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
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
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
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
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
    ap.add_argument("--resume", action="store_true", help="resume from --checkpoint if it exists")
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

    encoders, graph_assets, splits = load_or_build_dataset(
        args.task, args.split_seed, force_regen=args.force_regen,
        encoders=external_encoders, encoders_tag=encoders_tag,
    )
    print(
        f"train={len(splits['train'])} val={len(splits['val'])} "
        f"trans_test={len(splits['trans_test'])} ind_test={len(splits['ind_test'])}"
    )
    print(f"node feature dim: {encoders.node_dim}, edge feature dim: {encoders.edge_dim}")

    targets = REGRESSION_TARGETS if args.task == "regression" else ["valid"]
    model = GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=targets).to(device)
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
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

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
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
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

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            opt.zero_grad()
            if args.task == "regression":
                loss, _, _ = regression_step(model, batch, device, use_amp=use_amp)
            else:
                loss, _, _ = classification_step(model, batch, device, use_amp=use_amp)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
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

        print(f"{msg} ({time.time() - t0:.1f}s)")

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
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "scaler_state": scaler.state_dict(),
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
        torch.save({"model_state": state, "epoch": sel_epoch, "args": vars(args)}, best_model_path)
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

    out_path = args.out or os.path.join(
        os.path.dirname(__file__), "..", "..", "notes", f"results_{args.task}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
