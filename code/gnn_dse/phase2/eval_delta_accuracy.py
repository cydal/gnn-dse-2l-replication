"""Phase 2: evaluate delta-accuracy on the mined single-pragma-edit pairs
(phase2/mine_pragma_pairs.py's output) -- the actual point of Phase 2 per
chip-dse-research-plan.md section 8: does a model's *predicted* change
between two configs match the *real* change, not just whether its
absolute predictions are individually close.

For each mined pair (kernel, from_point, to_point, ground-truth delta),
runs BOTH endpoints through a trained model, takes the predicted delta
in the SAME transformed target space the model is trained on
(log2(1e7/perf)/2 -- comparing in this space, not raw perf, avoids
back-transform noise and matches what the model actually optimizes),
and reports:
  - sign-agreement rate: does predicted delta have the same sign as
    ground truth?
  - magnitude relative error: |pred_delta - true_delta| / (|true_delta| + eps)

Reported overall, split by Trans-kernel vs Ind-kernel pairs (the actual
point: does delta-accuracy hold up on unseen kernel structure the way
absolute accuracy doesn't), and per-kernel for fdtd-2d/gemm-ncubed
specifically (same reporting discipline as every other result in this
project since the root-cause finding).

Reuses existing graph-construction code (build_node_matrix,
build_graph_assets / harp's LazyHarpDataset construction) directly --
does not reimplement feature engineering.
"""
import argparse
import json
import math
import os
import sys

import torch
from torch_geometric.data import Data, Batch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/gnn_dse

from dataset import (  # noqa: E402
    IND_TEST_KERNELS, REGRESSION_TARGETS, build_records_for_kernel, fit_encoders, build_graph_assets,
)
from features import build_node_matrix  # noqa: E402
from model import GNN_DSE_2L  # noqa: E402
from graphs import kernel_names  # noqa: E402

GNN_DSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(GNN_DSE_DIR, "..", "..", "data", "data")
HLSYN_DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
HLSYN_GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")
DEFAULT_PAIRS_PATH = os.path.join(GNN_DSE_DIR, "..", "..", "notes", "pragma_pairs_v18.json")

PERF_LOG2_NORMALIZER = 1e7


def perf_to_log2(perf):
    if perf is None or perf <= 0:
        return None
    return math.log2(PERF_LOG2_NORMALIZER / perf) / 2


def point_key(point):
    """Canonical string key for a pragma point dict -- used to match a
    mined pair's endpoint (a raw point dict) to the exact record
    build_records_for_kernel produces for that kernel."""
    return json.dumps(point, sort_keys=True)


def load_baseline_model(checkpoint_path, in_dim, edge_dim, device):
    model = GNN_DSE_2L(in_dim=in_dim, edge_dim=edge_dim, targets=REGRESSION_TARGETS).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["best_state"])
    model.eval()
    return model


def build_data_for_record(rec, assets, encoders):
    x = build_node_matrix(assets.node_ids, assets.node_index, assets.static, assets.pragma_nodes, rec.point, encoders)
    return Data(x=x, edge_index=assets.edge_index, edge_attr=assets.edge_attr)


@torch.no_grad()
def predict_perf_log2_baseline(model, data, device):
    batch = Batch.from_data_list([data]).to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    return out["perf"].item()


def evaluate_kernel(kernel, pairs, model, assets, encoders, device):
    """Returns list of per-pair dicts with predicted + true deltas."""
    records = build_records_for_kernel(HLSYN_DESIGNS_DIR, kernel, task="regression")
    by_key = {point_key(r.point): r for r in records}

    results = []
    for pair in pairs:
        from_rec = by_key.get(point_key(pair["from_point"]))
        to_rec = by_key.get(point_key(pair["to_point"]))
        if from_rec is None or to_rec is None:
            continue  # shouldn't happen -- mined pairs come from the same regression-eligible filter
        from_data = build_data_for_record(from_rec, assets, encoders)
        to_data = build_data_for_record(to_rec, assets, encoders)
        pred_from = predict_perf_log2_baseline(model, from_data, device)
        pred_to = predict_perf_log2_baseline(model, to_data, device)
        pred_delta = pred_to - pred_from
        true_delta = pair["delta_perf_log2"]
        if true_delta is None:
            continue
        results.append({
            "pragma_dim": pair["pragma_dim"],
            "pred_delta": pred_delta,
            "true_delta": true_delta,
            "sign_match": (pred_delta >= 0) == (true_delta >= 0),
            "abs_rel_error": abs(pred_delta - true_delta) / (abs(true_delta) + 1e-6),
        })
    return results


def summarize(results, label):
    if not results:
        print(f"{label}: no pairs")
        return None
    sign_match_rate = sum(r["sign_match"] for r in results) / len(results)
    mean_abs_rel_error = sum(r["abs_rel_error"] for r in results) / len(results)
    median_abs_rel_error = sorted(r["abs_rel_error"] for r in results)[len(results) // 2]
    print(
        f"{label}: n={len(results)} sign_match_rate={sign_match_rate:.4f} "
        f"mean_abs_rel_error={mean_abs_rel_error:.4f} median_abs_rel_error={median_abs_rel_error:.4f}"
    )
    return {
        "n": len(results), "sign_match_rate": sign_match_rate,
        "mean_abs_rel_error": mean_abs_rel_error, "median_abs_rel_error": median_abs_rel_error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to a train.py-produced checkpoint (.pt) with 'best_state'")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS_PATH)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"device: {device}")

    with open(args.pairs) as f:
        all_pairs = json.load(f)

    kernels = kernel_names(HLSYN_DESIGNS_DIR)
    encoders, graph_cache = fit_encoders(HLSYN_GRAPHS_DIR, kernels)
    graph_assets = build_graph_assets(HLSYN_GRAPHS_DIR, kernels, encoders, graph_cache)
    in_dim = next(iter(graph_assets.values())).static.shape[1]
    model = load_baseline_model(args.checkpoint, in_dim, encoders.edge_dim, device)

    trans_results, ind_results = [], []
    per_kernel_summary = {}
    for kernel, kernel_data in all_pairs.items():
        pairs = kernel_data["pairs"]
        if kernel not in graph_assets or not pairs:
            continue
        results = evaluate_kernel(kernel, pairs, model, graph_assets[kernel], encoders, device)
        per_kernel_summary[kernel] = summarize(results, kernel)
        if kernel in IND_TEST_KERNELS:
            ind_results.extend(results)
        else:
            trans_results.extend(results)

    print()
    overall_trans = summarize(trans_results, "OVERALL Trans-kernel pairs")
    overall_ind = summarize(ind_results, "OVERALL Ind-kernel (unseen) pairs")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({
                "overall_trans": overall_trans, "overall_ind": overall_ind,
                "per_kernel": per_kernel_summary,
            }, f, indent=2)
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
