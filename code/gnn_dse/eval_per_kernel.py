"""Per-kernel Trans/Ind RMSE breakdown (GUIDANCE.md 2026-12-05, item 4) --
using an already-trained checkpoint, no new training. Reuses train.py's
dataset loading/model construction; just regroups trans_test/ind_test by
each record's kernel instead of pooling them, and runs
evaluate_regression per kernel subset.

Usage:
  python eval_per_kernel.py --checkpoint ../../notes/best_model_regression_seed123.pt --split_seed 123
"""
import argparse
import collections
import functools
import json
import os
import pickle
import sys

print = functools.partial(print, flush=True)

import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(__file__))
from train import load_or_build_dataset, to_loader, evaluate_regression, get_device
from model import GNN_DSE_2L
from dataset import REGRESSION_TARGETS


def per_kernel_rmse(model, dataset, device, batch_size=64, use_amp=False):
    by_kernel = collections.defaultdict(list)
    for i, rec in enumerate(dataset.records):
        by_kernel[rec.kernel].append(i)

    results = {}
    for kernel, idxs in sorted(by_kernel.items()):
        subset = Subset(dataset, idxs)
        loader = to_loader(subset, batch_size, shuffle=False)
        rmse = evaluate_regression(model, loader, device, use_amp=use_amp)
        results[kernel] = {"n": len(idxs), **rmse}
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split_seed", type=int, default=123)
    ap.add_argument(
        "--encoders_from", default=None,
        help="pickled GraphEncoders to featurize HLSyn through (for a checkpoint whose "
        "conv_first was transplanted via --transplant_mode full with --encoders_from).",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = get_device()
    external_encoders, encoders_tag = None, None
    if args.encoders_from:
        with open(args.encoders_from, "rb") as f:
            external_encoders = pickle.load(f)
        encoders_tag = "extvocab"
    encoders, graph_assets, splits = load_or_build_dataset(
        "regression", args.split_seed, encoders=external_encoders, encoders_tag=encoders_tag
    )
    model = GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded {args.checkpoint}")

    out = {}
    for split_name in ["trans_test", "ind_test"]:
        print(f"\n=== {split_name} ===")
        per_kernel = per_kernel_rmse(model, splits[split_name], device)
        for kernel, m in per_kernel.items():
            print(f"  {kernel:<20} n={m['n']:<5} ALL={m['ALL']:.4f}")
        out[split_name] = per_kernel

    out_path = args.out or (args.checkpoint + ".per_kernel.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
