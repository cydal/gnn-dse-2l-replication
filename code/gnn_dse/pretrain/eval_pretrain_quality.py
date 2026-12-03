"""Per-class auxiliary edge-classification accuracy for a trained
PretrainModel checkpoint (GUIDANCE.md 2026-12-05, item 1) -- overall
accuracy was already logged during training, but that number is
dominated by the majority "no-edge" class given how imbalanced these
categories are by construction (loop-carried-dependency/memory-alias are
rare). Reports per-class accuracy/precision/recall/support on the same
held-out val split pretrain_train.py used, so the rare-but-critical
classes' learned-or-not status isn't hidden by the overall number.

Usage:
  python eval_pretrain_quality.py --corpus_dir ../../../data/pretrain_corpus \
    --checkpoint ../../../cache/pretrain_ckpt_run1.pt \
    --encoders_path hlsyn   # or a path to a pickled GraphEncoders, e.g. run2's vocab
"""
import argparse
import functools
import os
import pickle
import sys

print = functools.partial(print, flush=True)

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import fit_encoders  # noqa: E402
from graphs import kernel_names  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrain_dataset import ProgramlPretrainDataset  # noqa: E402
from pretrain_model import PretrainModel  # noqa: E402
from mask_and_pairs import EDGE_CATEGORIES  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "data")
DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")


def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--checkpoint", required=True, help="a pretrain_train.py periodic checkpoint (full model, not the final encoder-only --out)")
    ap.add_argument(
        "--encoders_path", required=True,
        help="'hlsyn' to refit HLSyn's own vocab (what run1 used), or a path to a "
        "pickled GraphEncoders (e.g. pretrain_vocab_encoders.pkl, what run2 used).",
    )
    ap.add_argument("--seed", type=int, default=0, help="must match the --seed pretrain_train.py used, to reproduce the same val split")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    device = get_device()
    if args.encoders_path == "hlsyn":
        encoders, _ = fit_encoders(GRAPHS_DIR, kernel_names(DESIGNS_DIR))
    else:
        with open(args.encoders_path, "rb") as f:
            encoders = pickle.load(f)
    print(f"encoders: node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}")

    full_dataset = ProgramlPretrainDataset(args.corpus_dir, encoders, seed=args.seed)
    n = len(full_dataset)
    n_val = max(1, int(n * args.val_frac))
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx = perm[:n_val]
    val_loader = DataLoader(torch.utils.data.Subset(full_dataset, val_idx), batch_size=args.batch_size, shuffle=False)
    print(f"val set: {len(val_idx)} graphs")

    model = PretrainModel(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded checkpoint from {args.checkpoint} (epoch {ckpt.get('epoch')})")

    n_classes = len(EDGE_CATEGORIES)
    correct = torch.zeros(n_classes, dtype=torch.long)
    support = torch.zeros(n_classes, dtype=torch.long)
    pred_count = torch.zeros(n_classes, dtype=torch.long)
    total_correct, total = 0, 0

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            if batch.pair_src.numel() == 0:
                continue
            _, z_full = model(batch.x, batch.edge_index, batch.edge_attr, batch.mask_indices)
            logits = model.edge_classifier(z_full, batch.pair_src, batch.pair_dst)
            pred = logits.argmax(dim=-1)
            labels = batch.pair_label
            total_correct += (pred == labels).sum().item()
            total += labels.numel()
            for c in range(n_classes):
                mask = labels == c
                support[c] += mask.sum().item()
                correct[c] += (pred[mask] == c).sum().item()
                pred_count[c] += (pred == c).sum().item()

    print(f"\noverall accuracy: {total_correct / max(total, 1):.4f} ({total_correct}/{total})\n")
    print(f"{'class':<28}{'support':>10}{'recall':>10}{'precision':>12}")
    for c, name in enumerate(EDGE_CATEGORIES):
        recall = correct[c].item() / support[c].item() if support[c] > 0 else float("nan")
        precision = correct[c].item() / pred_count[c].item() if pred_count[c] > 0 else float("nan")
        print(f"{name:<28}{support[c].item():>10}{recall:>10.4f}{precision:>12.4f}")


if __name__ == "__main__":
    main()
