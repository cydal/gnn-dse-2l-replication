"""GUIDANCE.md 2026-12-13: low-cost, reversible diagnostic on the 3
already-completed (and already-negative) Track B checkpoints -- no new
GPU training. For each checkpoint: (1) per-kernel Trans/Ind breakdown
(reusing eval_per_kernel.py's logic), and (2) whether the model actually
learned to USE the added feature column(s), or effectively ignored them
-- measured as the learned weight magnitude on those specific input
columns (in conv_first's lin_key/lin_query/lin_value/lin_skip for node
features, lin_edge for the typed-edge case) relative to the average
magnitude across all other columns. A column with near-zero weight norm
relative to the rest is a column the model learned to ignore; a
comparable or larger norm means the model DID pick up a signal from it
(which, combined with the feature making Trans/Ind worse, would mean the
model learned something actively unhelpful, not nothing).

Usage:
  python diagnose_trackb_features.py
"""
import functools
import json
import os
import sys

print = functools.partial(print, flush=True)

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train import load_or_build_dataset, get_device, to_loader, evaluate_regression
from model import GNN_DSE_2L
from dataset import REGRESSION_TARGETS
from eval_per_kernel import per_kernel_rmse

NOTES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "notes")

VARIANTS = {
    "trackB1_typededge": {
        "checkpoint": "best_model_regression_seed123_trackB1_typededge_selected_by_val.pt",
        "dataset_kwargs": {"typed_edges": True},
        "extra_node_dims": 0,
        "extra_edge_dims": 4,
        "new_node_cols": [],
        "new_edge_cols": list(range(7, 11)),  # [control, data, loop_carried, alias], appended after flow(5)+position(2)=7
    },
    "trackB2_critpath": {
        "checkpoint": "best_model_regression_seed123_trackB2_critpath_selected_by_val.pt",
        "dataset_kwargs": {"critical_path_feature": True},
        "extra_node_dims": 1,
        "extra_edge_dims": 0,
        "new_node_cols": [158],
        "new_edge_cols": [],
    },
    "trackB3_iiest": {
        "checkpoint": "best_model_regression_seed123_trackB3_iiest_selected_by_val.pt",
        "dataset_kwargs": {"ii_estimate_feature": True},
        "extra_node_dims": 1,
        "extra_edge_dims": 0,
        "new_node_cols": [158],
        "new_edge_cols": [],
    },
}


def weight_col_norms(weight, cols):
    """weight: (out, in) tensor. Returns (mean_norm_of_cols, mean_norm_of_rest)."""
    all_cols = set(range(weight.shape[1]))
    rest = sorted(all_cols - set(cols))
    col_norms = weight[:, cols].norm(dim=0).mean().item() if cols else float("nan")
    rest_norms = weight[:, rest].norm(dim=0).mean().item() if rest else float("nan")
    return col_norms, rest_norms


def main():
    device = get_device()
    out = {}
    for name, cfg in VARIANTS.items():
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        ckpt_path = os.path.join(NOTES_DIR, cfg["checkpoint"])
        if not os.path.exists(ckpt_path):
            print(f"  checkpoint not found: {ckpt_path}, skipping")
            continue

        encoders, graph_assets, splits = load_or_build_dataset("regression", 123, **cfg["dataset_kwargs"])
        in_dim = encoders.node_dim + cfg["extra_node_dims"]
        edge_dim = encoders.edge_dim + cfg["extra_edge_dims"]
        model = GNN_DSE_2L(in_dim=in_dim, edge_dim=edge_dim, targets=REGRESSION_TARGETS).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        print(f"  loaded {ckpt_path} (in_dim={in_dim}, edge_dim={edge_dim})")

        # (1) per-kernel breakdown
        variant_out = {}
        for split_name in ["trans_test", "ind_test"]:
            per_kernel = per_kernel_rmse(model, splits[split_name], device)
            print(f"  {split_name}:")
            for kernel, m in sorted(per_kernel.items()):
                print(f"    {kernel:<20} n={m['n']:<5} ALL={m['ALL']:.4f}")
            variant_out[split_name] = per_kernel

        # (2) is the new feature actually used, or ignored?
        usage = {}
        if cfg["new_node_cols"]:
            for pname in ["lin_key", "lin_query", "lin_value", "lin_skip"]:
                w = getattr(model.conv_first, pname).weight.detach().cpu()
                new_norm, rest_norm = weight_col_norms(w, cfg["new_node_cols"])
                ratio = new_norm / rest_norm if rest_norm else float("nan")
                usage[f"conv_first.{pname}"] = {"new_col_norm": new_norm, "rest_col_norm": rest_norm, "ratio": ratio}
                print(f"  conv_first.{pname}: new_col_norm={new_norm:.4f} rest_col_norm={rest_norm:.4f} ratio={ratio:.3f}")
        if cfg["new_edge_cols"]:
            w = model.conv_first.lin_edge.weight.detach().cpu()
            new_norm, rest_norm = weight_col_norms(w, cfg["new_edge_cols"])
            ratio = new_norm / rest_norm if rest_norm else float("nan")
            usage["conv_first.lin_edge"] = {"new_col_norm": new_norm, "rest_col_norm": rest_norm, "ratio": ratio}
            print(f"  conv_first.lin_edge: new_col_norm={new_norm:.4f} rest_col_norm={rest_norm:.4f} ratio={ratio:.3f}")

        variant_out["feature_usage"] = usage
        out[name] = variant_out

    out_path = os.path.join(NOTES_DIR, "trackb_diagnostic.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
